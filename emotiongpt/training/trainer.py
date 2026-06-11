"""Adapter + QLoRA trainer.

Modes:
  smoke (default): CPU-friendly proxy LM + fusion (CI / no GPU).
  qlora: 4-bit Qwen2.5 + MMProjector + fusion + LoRA on real data.
"""

import json
import math
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..config import load_config, default_config_path
from ..pipeline import EmotionReasoningPipeline
from .dataset import build_train_dataset, collate_batch
from .losses import compute_causal_lm_loss, build_labels, IGNORE_INDEX

LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


class _ProxyLM(nn.Module):
    """Tiny LM for offline training smoke tests (no HF download)."""

    def __init__(self, vocab_size: int = 32000, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(hidden, nhead=4, batch_first=True)
            for _ in range(layers)
        ])
        self.lm_head = nn.Linear(hidden, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return type("Out", (), {"logits": self.lm_head(x)})()


class AdapterTrainer:
    def __init__(self, config: Optional[dict] = None, smoke: Optional[bool] = None):
        self.config = config or load_config(default_config_path())
        tcfg = self.config.get("training", {})
        self.smoke = smoke if smoke is not None else not bool(
            tcfg.get("qlora", False) and self.config["model"].get("use_pretrained")
        )
        self.lr = float(tcfg.get("learning_rate", 1e-4))
        self.epochs = int(tcfg.get("epochs", 3))
        self.batch_size = int(tcfg.get("batch_size", 2))
        self.output_dir = tcfg.get("output_dir", "checkpoints")
        self.max_seq_len = int(tcfg.get("max_seq_len", 512))
        self.grad_accum = int(tcfg.get("grad_accum", 4))
        self.warmup_ratio = float(tcfg.get("warmup_ratio", 0.1))
        self.log_path = os.path.join(self.output_dir, "train_log.jsonl")

        self._use_real_lora = False
        self._proxy_lm: Optional[_ProxyLM] = None
        self.optimizer = None
        self.scheduler = None
        self.global_step = 0
        self.trainable_params = 0
        self.total_params = 0

        if self.smoke:
            self._init_smoke()
        else:
            self._init_qlora(tcfg)

    def _init_smoke(self):
        self.pipe = EmotionReasoningPipeline(self.config, load_llm=False)
        self._proxy_lm = _ProxyLM()
        trainable = list(self.pipe.fusion.parameters()) + list(self._proxy_lm.parameters())
        self.optimizer = torch.optim.AdamW(trainable, lr=self.lr)
        self.trainable_params = sum(p.numel() for p in trainable if p.requires_grad)
        self.total_params = self.trainable_params
        print(f"[Trainer] Smoke mode: trainable={self.trainable_params:,}")

    def _init_qlora(self, tcfg: dict):
        cfg = dict(self.config)
        cfg.setdefault("training", {})["qlora"] = True
        self.pipe = EmotionReasoningPipeline(cfg, load_llm=True)
        if self.pipe._llm is None:
            raise RuntimeError("QLoRA training requires a loaded LLM; check use_pretrained and deps.")

        self._setup_lora(tcfg)
        trainable = (
            list(self.pipe.fusion.parameters())
            + list(self.pipe.mm_projector.parameters())
            + [p for p in self.pipe._llm.parameters() if p.requires_grad]
        )
        self.optimizer = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=0.01)
        self.trainable_params = sum(p.numel() for p in trainable if p.requires_grad)
        self.total_params = sum(p.numel() for p in self.pipe._llm.parameters())
        self.total_params += sum(p.numel() for p in self.pipe.fusion.parameters())
        self.total_params += sum(p.numel() for p in self.pipe.mm_projector.parameters())
        print(f"[Trainer] QLoRA mode: trainable={self.trainable_params:,} / "
              f"total≈{self.total_params:,} ({100*self.trainable_params/max(self.total_params,1):.2f}%)")

    def _setup_lora(self, tcfg: dict):
        try:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            if tcfg.get("load_in_4bit", False):
                self.pipe._llm = prepare_model_for_kbit_training(self.pipe._llm)
            if tcfg.get("gradient_checkpointing", True):
                self.pipe._llm.gradient_checkpointing_enable()
            lora_cfg = LoraConfig(
                r=int(tcfg.get("lora_rank", 8)),
                lora_alpha=int(tcfg.get("lora_alpha", 16)),
                target_modules=tcfg.get("lora_target_modules", LORA_TARGET_MODULES),
                lora_dropout=float(tcfg.get("lora_dropout", 0.05)),
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.pipe._llm = get_peft_model(self.pipe._llm, lora_cfg)
            self._use_real_lora = True
            self.pipe._llm.print_trainable_parameters()
        except Exception as exc:
            raise RuntimeError(f"LoRA setup failed: {exc}") from exc

    def _tokenize_pair_smoke(self, prompt: str, target: str):
        text = prompt + target
        ids = [min(ord(c), 31999) for c in text[:self.max_seq_len]]
        if len(ids) < 2:
            ids = [0, 1]
        input_ids = torch.tensor([ids], dtype=torch.long)
        labels = build_labels(input_ids, prompt_len=min(len(prompt), len(ids) - 1))
        return input_ids, labels

    def _log_step(self, record: dict):
        os.makedirs(self.output_dir, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def train_step(self, batch: Dict) -> float:
        if self.smoke:
            return self._train_step_smoke(batch)
        return self._train_step_qlora(batch)

    def _train_step_smoke(self, batch: Dict) -> float:
        self.pipe.fusion.train()
        self._proxy_lm.train()
        total_loss = 0.0
        n = 0
        for sample, target_json in zip(batch["samples"], batch["target_jsons"]):
            prompt, _ = self.pipe.build_prompt_text(sample)
            input_ids, labels = self._tokenize_pair_smoke(prompt, target_json)
            out = self._proxy_lm(input_ids)
            loss = compute_causal_lm_loss(out.logits, labels)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            n += 1
        return total_loss / max(n, 1)

    def _train_step_qlora(self, batch: Dict) -> float:
        self.pipe.fusion.train()
        self.pipe.mm_projector.train()
        self.pipe._llm.train()
        total_loss = 0.0
        n = 0
        self.optimizer.zero_grad()
        for i, (sample, target_json) in enumerate(zip(batch["samples"], batch["target_jsons"])):
            lm_in = self.pipe.build_training_inputs(sample, target_json)
            out = self.pipe._llm(
                inputs_embeds=lm_in.inputs_embeds,
                attention_mask=lm_in.attention_mask,
            )
            loss = compute_causal_lm_loss(out.logits, lm_in.labels)
            scaled = loss / self.grad_accum
            scaled.backward()
            total_loss += loss.item()
            n += 1
            if (i + 1) % self.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.pipe._llm.parameters() if p.requires_grad]
                    + list(self.pipe.fusion.parameters())
                    + list(self.pipe.mm_projector.parameters()),
                    1.0,
                )
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1
                self._log_step({"step": self.global_step, "loss": round(loss.item(), 4)})
        if n % self.grad_accum != 0:
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad()
            self.global_step += 1
        return total_loss / max(n, 1)

    def train(self) -> Dict:
        ds = build_train_dataset(self.config)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_batch)
        total_steps = max(1, math.ceil(len(loader) / max(self.grad_accum, 1)) * self.epochs)
        warmup = int(total_steps * self.warmup_ratio)
        if not self.smoke and self.optimizer is not None:
            def lr_lambda(step):
                if step < warmup:
                    return float(step) / max(1, warmup)
                progress = (step - warmup) / max(1, total_steps - warmup)
                return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        history = []
        os.makedirs(self.output_dir, exist_ok=True)
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            steps = 0
            for batch in loader:
                loss = self.train_step(batch)
                epoch_loss += loss
                steps += 1
            avg = epoch_loss / max(steps, 1)
            history.append({"epoch": epoch, "loss": round(avg, 4)})
            print(f"Epoch {epoch}/{self.epochs}  loss={avg:.4f}")
            self._log_step({"epoch": epoch, "epoch_loss": round(avg, 4)})

        path = self._save_checkpoint(history)
        return {
            "history": history,
            "checkpoint": path,
            "lora_enabled": self._use_real_lora,
            "smoke": self.smoke,
            "trainable_params": self.trainable_params,
            "data_source": getattr(ds, "source", "unknown"),
        }

    def _save_checkpoint(self, history: List[dict]) -> str:
        ckpt = {
            "fusion": self.pipe.fusion.state_dict(),
            "mm_projector": self.pipe.mm_projector.state_dict(),
            "history": history,
            "lora_enabled": self._use_real_lora,
            "smoke": self.smoke,
            "trainable_params": self.trainable_params,
        }
        if self.smoke and self._proxy_lm is not None:
            ckpt["proxy_lm"] = self._proxy_lm.state_dict()
        path = os.path.join(self.output_dir, "adapter_final.pt")
        torch.save(ckpt, path)
        if self._use_real_lora:
            lora_dir = os.path.join(self.output_dir, "lora_adapter")
            self.pipe._llm.save_pretrained(lora_dir)
            print(f"LoRA adapter saved: {lora_dir}")
        print(f"Checkpoint saved: {path}")
        return path

    @torch.no_grad()
    def evaluate_audit_rate(self, profiles: List[str] = None) -> Dict:
        profiles = profiles or ["happy", "sad", "angry"]
        self.pipe.fusion.eval()
        if hasattr(self.pipe, "mm_projector"):
            self.pipe.mm_projector.eval()
        passed = 0
        from ..data.synthetic import make_sample
        for i, p in enumerate(profiles):
            res = self.pipe.run(make_sample(p, seed=i))
            if res.audit.ok:
                passed += 1
        rate = passed / len(profiles)
        return {"audit_pass_rate": rate, "n": len(profiles), "passed": passed}

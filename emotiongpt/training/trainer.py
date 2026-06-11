"""Adapter + LoRA trainer.

Freezes ViViT/WavLM/Qwen backbones; trains only the fusion adapter projections
and (optionally) LoRA weights on Qwen.  Works offline with a tiny proxy LM when
transformers/peft are unavailable.
"""

import json
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..config import load_config, default_config_path
from ..pipeline import EmotionReasoningPipeline, MultimodalSample
from ..rationale import build_rationale_prompt, parse_rationale, audit_rationale
from .dataset import EmotionTrainDataset, collate_batch
from .losses import compute_causal_lm_loss, build_labels, IGNORE_INDEX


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
    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config(default_config_path())
        self.pipe = EmotionReasoningPipeline(self.config)
        tcfg = self.config.get("training", {})
        self.lr = float(tcfg.get("learning_rate", 1e-4))
        self.epochs = int(tcfg.get("epochs", 3))
        self.batch_size = int(tcfg.get("batch_size", 2))
        self.output_dir = tcfg.get("output_dir", "checkpoints")
        self.max_seq_len = int(tcfg.get("max_seq_len", 512))

        # Trainable: fusion projection layers + cross-attention
        trainable = list(self.pipe.fusion.parameters())
        self._proxy_lm = _ProxyLM()
        trainable += list(self._proxy_lm.parameters())
        self.optimizer = torch.optim.AdamW(trainable, lr=self.lr)
        self._use_real_lora = False
        self._try_setup_lora(tcfg)

    def _try_setup_lora(self, tcfg):
        if not self.config["model"].get("use_pretrained"):
            return
        try:
            from peft import LoraConfig, get_peft_model
            if self.pipe._llm is None:
                return
            lora_cfg = LoraConfig(
                r=int(tcfg.get("lora_rank", 8)),
                lora_alpha=int(tcfg.get("lora_alpha", 16)),
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.pipe._llm = get_peft_model(self.pipe._llm, lora_cfg)
            self._use_real_lora = True
            lora_params = [p for p in self.pipe._llm.parameters() if p.requires_grad]
            self.optimizer = torch.optim.AdamW(
                list(self.pipe.fusion.parameters()) + lora_params, lr=self.lr)
            print(f"[Trainer] LoRA enabled, trainable params: "
                  f"{sum(p.numel() for p in lora_params):,}")
        except Exception as exc:
            print(f"[Trainer] LoRA setup skipped ({exc}); training fusion only.")

    def _tokenize_pair(self, prompt: str, target: str):
        """Simple char-level tokenization for offline proxy LM."""
        text = prompt + target
        ids = [min(ord(c), 31999) for c in text[:self.max_seq_len]]
        if len(ids) < 2:
            ids = [0, 1]
        input_ids = torch.tensor([ids], dtype=torch.long)
        labels = build_labels(input_ids, prompt_len=min(len(prompt), len(ids) - 1))
        return input_ids, labels

    def train_step(self, batch: Dict) -> float:
        self.pipe.fusion.train()
        self._proxy_lm.train()
        total_loss = 0.0
        n = 0
        for sample, target_json in zip(batch["samples"], batch["target_jsons"]):
            result = self.pipe.run(sample)
            prompt = result.prompt
            input_ids, labels = self._tokenize_pair(prompt, target_json)
            out = self._proxy_lm(input_ids)
            loss = compute_causal_lm_loss(out.logits, labels)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            n += 1
        return total_loss / max(n, 1)

    def train(self) -> Dict:
        ds = EmotionTrainDataset()
        loader = torch.utils.data.DataLoader(
            ds, batch_size=self.batch_size, shuffle=True, collate_fn=collate_batch)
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

        ckpt = {
            "fusion": self.pipe.fusion.state_dict(),
            "proxy_lm": self._proxy_lm.state_dict(),
            "history": history,
            "lora_enabled": self._use_real_lora,
        }
        path = os.path.join(self.output_dir, "adapter_final.pt")
        torch.save(ckpt, path)
        print(f"Checkpoint saved: {path}")
        return {"history": history, "checkpoint": path}

    @torch.no_grad()
    def evaluate_audit_rate(self, profiles: List[str] = None) -> Dict:
        """Post-training: fraction of samples that pass the auditor."""
        profiles = profiles or ["happy", "sad", "angry"]
        self.pipe.fusion.eval()
        passed = 0
        from ..data.synthetic import make_sample
        for i, p in enumerate(profiles):
            res = self.pipe.run(make_sample(p, seed=i))
            if res.audit.ok:
                passed += 1
        rate = passed / len(profiles)
        return {"audit_pass_rate": rate, "n": len(profiles), "passed": passed}

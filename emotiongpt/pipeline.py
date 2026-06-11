"""End-to-end multimodal emotion-reasoning pipeline.

Flow:
    raw sample --> [ViViT | WavLM | OpenFace | Subtitle] encoders (frozen)
               --> temporal alignment + parallel fusion (trainable)
               --> MMProjector soft-prompt prefix
               --> Qwen2.5 + QLoRA (trainable) or rule reasoner (offline)
               --> StructuredRationale --> audit
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .registry import registry
from .encoders import EncoderOutput  # noqa: F401
from .encoders import vivit_encoder, wavlm_encoder, openface_encoder, text_encoder  # noqa
from .fusion import ParallelFusion
from .fusion.temporal_fusion import FusedModalities, MODALITIES
from .models.mm_projector import (
    MMProjector, MultimodalLMInputs, build_labels_for_mm_prefix, build_multimodal_inputs,
)
from .rationale import (
    build_rationale_prompt, parse_rationale, audit_rationale,
    StructuredRationale, EvidenceItem, AuditReport,
)
from . import perception

DEFAULT_QUESTION = "Please recognize all possible emotional states of the character."

STRATEGY_BANK = {
    "happy": "Mirror the positive tone and keep the interaction light and encouraging.",
    "positive": "Reinforce the positive momentum and offer next steps.",
    "sad": "Acknowledge the feeling, slow down, and offer supportive options.",
    "negative": "Validate the concern, reduce pressure, and clarify expectations.",
    "angry": "De-escalate: acknowledge frustration before proposing solutions.",
    "fear": "Reassure, provide concrete information, and reduce uncertainty.",
    "disgust": "Acknowledge discomfort and pivot to a more acceptable option.",
    "surprise": "Confirm understanding and give the person time to process.",
    "neutral": "Proceed normally while monitoring for emerging cues.",
    "joy": "Mirror the positive tone and keep the interaction light and encouraging.",
}


@dataclass
class MultimodalSample:
    video: Optional[object] = None
    audio: Optional[object] = None
    face: Optional[object] = None
    subtitle: Optional[str] = None
    label: Optional[str] = None
    sample_id: Optional[str] = None


@dataclass
class PipelineResult:
    prompt: str
    rationale: StructuredRationale
    audit: AuditReport
    encoders: Dict[str, str] = field(default_factory=dict)
    fused_shapes: Dict[str, list] = field(default_factory=dict)
    backend: str = "rule-reasoner"
    mm_token_count: int = 0


class EmotionReasoningPipeline:
    def __init__(self, config: dict, load_llm: bool = None):
        m = config["model"]
        self.config = config
        self.common_dim = int(m.get("common_dim", 768))
        self.use_pretrained = bool(m.get("use_pretrained", False))
        n_tokens = int(m.get("fusion_tokens", 8))
        self.llm_hidden = int(m.get("llm_hidden_size", 1536))

        VEnc = registry.get("visual_encoder", m.get("visual_encoder", "ViViT"))
        AEnc = registry.get("acoustic_encoder", m.get("acoustic_encoder", "WavLM"))
        FEnc = registry.get("face_encoder", m.get("face_encoder", "OpenFace"))
        TEnc = registry.get("text_encoder", m.get("text_encoder", "Subtitle"))

        self.video_enc = VEnc(hidden_size=self.common_dim,
                              use_pretrained=self.use_pretrained,
                              hf_id=m.get("vivit_id"), n_tokens=n_tokens)
        self.audio_enc = AEnc(hidden_size=self.common_dim,
                              use_pretrained=self.use_pretrained,
                              hf_id=m.get("wavlm_id"), n_tokens=n_tokens)
        self.face_enc = FEnc(hidden_size=self.common_dim, n_tokens=n_tokens)
        self.text_enc = TEnc(hidden_size=self.common_dim,
                             use_pretrained=self.use_pretrained,
                             hf_id=m.get("text_id"), n_tokens=max(4, n_tokens // 2))

        align = config.get("align", {})
        self.fusion = ParallelFusion(
            common_dim=self.common_dim,
            target_len=int(align.get("target_len", 16)),
            fusion_tokens=n_tokens,
            align_method=align.get("method", "linear"),
        )
        self.mm_projector = MMProjector(input_dim=self.common_dim,
                                        llm_hidden=self.llm_hidden)

        self._llm = None
        self._llm_tok = None
        should_load = load_llm if load_llm is not None else self.use_pretrained
        if should_load:
            self._try_load_llm(m.get("llm_id", "Qwen/Qwen2.5-7B-Instruct"),
                               training=bool(config.get("training", {}).get("qlora", False)))

    def _try_load_llm(self, llm_id: str, training: bool = False):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._llm_tok = AutoTokenizer.from_pretrained(llm_id, trust_remote_code=True)
            if self._llm_tok.pad_token is None:
                self._llm_tok.pad_token = self._llm_tok.eos_token

            tcfg = self.config.get("training", {})
            use_4bit = bool(tcfg.get("load_in_4bit", False))
            kwargs = {"trust_remote_code": True}
            if use_4bit:
                from transformers import BitsAndBytesConfig
                compute_dtype = torch.bfloat16 if tcfg.get("bf16", True) else torch.float16
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                kwargs["device_map"] = "auto"
            else:
                kwargs["torch_dtype"] = "auto"
                kwargs["device_map"] = "auto"

            self._llm = AutoModelForCausalLM.from_pretrained(llm_id, **kwargs)
            if hasattr(self._llm.config, "hidden_size"):
                self.llm_hidden = int(self._llm.config.hidden_size)
                self.mm_projector = MMProjector(input_dim=self.common_dim,
                                                llm_hidden=self.llm_hidden)
            if not training:
                self._llm.eval()
            print(f"[LLM] Loaded {llm_id} (4bit={use_4bit}, training={training})")
        except Exception as exc:
            print(f"[LLM] Qwen load failed ({exc}); using rule reasoner.")
            self._llm = None
            self._llm_tok = None

    # ------------------------------------------------------------------ #
    def run(self, sample: MultimodalSample,
            user_message: str = DEFAULT_QUESTION) -> PipelineResult:
        encoded, backends = self.encode_sample(sample)
        fused = self.fuse_encoded(encoded)
        available = [e.modality for e in encoded]

        digests = self._digests(sample)
        context = {m: d["observation"] for m, d in digests.items()}
        prompt = build_rationale_prompt(context, user_message, available)

        mm_count = 0
        if self._llm is not None and self._llm_tok is not None:
            rationale, mm_count = self._llm_reason(prompt, fused)
            backend = "qwen2.5"
        else:
            rationale = self._rule_reason(digests)
            backend = "rule-reasoner"

        audit = audit_rationale(rationale, available)
        return PipelineResult(
            prompt=prompt, rationale=rationale, audit=audit,
            encoders=backends,
            fused_shapes={m: list(t.shape) for m, t in fused.tokens.items()},
            backend=backend,
            mm_token_count=mm_count,
        )

    def encode_sample(self, sample: MultimodalSample) -> Tuple[List[EncoderOutput], Dict[str, str]]:
        encoded: List[EncoderOutput] = []
        backends: Dict[str, str] = {}
        with torch.no_grad():
            if sample.audio is not None:
                o = self.audio_enc.encode(sample.audio)
                encoded.append(o)
                backends["audio"] = o.backend
            if sample.video is not None:
                o = self.video_enc.encode(sample.video)
                encoded.append(o)
                backends["video"] = o.backend
            if sample.face is not None:
                o = self.face_enc.encode(sample.face)
                encoded.append(o)
                backends["face"] = o.backend
            if sample.subtitle is not None:
                o = self.text_enc.encode(sample.subtitle)
                encoded.append(o)
                backends["text"] = o.backend
        if not encoded:
            raise ValueError("MultimodalSample has no modalities.")
        return encoded, backends

    def fuse_encoded(self, encoded: List[EncoderOutput]) -> FusedModalities:
        return self.fusion(encoded)

    def build_prompt_text(self, sample: MultimodalSample,
                          user_message: str = DEFAULT_QUESTION) -> Tuple[str, List[str]]:
        digests = self._digests(sample)
        context = {m: d["observation"] for m, d in digests.items()}
        available = list(digests.keys())
        return build_rationale_prompt(context, user_message, available), available

    def build_training_inputs(self, sample: MultimodalSample,
                              target_json: str,
                              user_message: str = DEFAULT_QUESTION) -> MultimodalLMInputs:
        if self._llm is None or self._llm_tok is None:
            raise RuntimeError("LLM required for build_training_inputs; use smoke trainer instead.")
        encoded, _ = self.encode_sample(sample)
        fused = self.fuse_encoded(encoded)
        prompt_text, _ = self.build_prompt_text(sample, user_message)
        return self._assemble_lm_inputs(fused, prompt_text, target_json)

    def _assemble_lm_inputs(self, fused: FusedModalities,
                            prompt_text: str,
                            target_json: Optional[str] = None) -> MultimodalLMInputs:
        device = self._llm_device()
        mm = self.mm_projector.project_fused_tokens(fused.tokens).to(device)

        if target_json is not None:
            prompt_ids_list = self._llm_tok(prompt_text, add_special_tokens=False)["input_ids"]
            target_ids_list = self._llm_tok(target_json, add_special_tokens=False)["input_ids"]
            full_ids = torch.tensor(
                [prompt_ids_list + target_ids_list], dtype=torch.long, device=device)
            prompt_ids = torch.tensor([prompt_ids_list], dtype=torch.long, device=device)
            text_embeds = self._llm.get_input_embeddings()(full_ids)
            labels = build_labels_for_mm_prefix(full_ids, prompt_ids, mm.shape[0])
            return build_multimodal_inputs(mm_embeds=mm, text_embeds=text_embeds, labels=labels)

        prompt_ids = self._llm_tok(prompt_text, return_tensors="pt",
                                   add_special_tokens=False).input_ids.to(device)
        text_embeds = self._llm.get_input_embeddings()(prompt_ids)
        return build_multimodal_inputs(mm_embeds=mm, text_embeds=text_embeds)

    def _llm_device(self):
        if hasattr(self._llm, "device"):
            return self._llm.device
        return next(self._llm.parameters()).device

    # ------------------------------------------------------------------ #
    def _digests(self, sample: MultimodalSample) -> Dict[str, dict]:
        out = {}
        if sample.audio is not None:
            d = perception.audio_digest(sample.audio)
            if d:
                out["audio"] = d
        if sample.video is not None:
            d = perception.video_digest(sample.video)
            if d:
                out["video"] = d
        if sample.face is not None:
            d = perception.face_digest(sample.face)
            if d:
                out["face"] = d
        if sample.subtitle is not None:
            d = perception.text_digest(sample.subtitle)
            if d:
                out["text"] = d
        return out

    def _rule_reason(self, digests: Dict[str, dict]) -> StructuredRationale:
        SUPPORTING = {"high-arousal", "low-arousal", "expressive", "neutral"}
        categorical: List[EvidenceItem] = []
        supporting: List[dict] = []
        votes: Dict[str, float] = {}
        for mod, d in digests.items():
            emo = d["emotion"]
            if emo in SUPPORTING:
                supporting.append({"modality": mod, "observation": d["observation"]})
            else:
                categorical.append(EvidenceItem(emotion=emo, modality=mod,
                                                observation=d["observation"]))
                votes[emo] = votes.get(emo, 0.0) + abs(d.get("score", 1.0)) + 1.0

        recognition = sorted(votes, key=votes.get, reverse=True)[:3]
        if not recognition:
            recognition = ["neutral"]

        top = recognition[0]
        evidence = [e for e in categorical if e.emotion in recognition]
        for s in supporting:
            evidence.append(EvidenceItem(emotion=top, modality=s["modality"],
                                       observation=s["observation"]))
        for emo in recognition:
            if not any(e.emotion == emo for e in evidence):
                src = next((e.modality for e in categorical if e.emotion == emo), "face")
                evidence.append(EvidenceItem(emo, src, "supporting categorical cue"))

        strategy = STRATEGY_BANK.get(top, STRATEGY_BANK["neutral"])
        return StructuredRationale(recognition=recognition, evidence=evidence,
                                   strategy=strategy,
                                   raw="(generated by offline rule reasoner)")

    def _llm_reason(self, prompt: str,
                    fused: FusedModalities) -> Tuple[StructuredRationale, int]:
        lm_in = self._assemble_lm_inputs(fused, prompt, target_json=None)
        mm_count = lm_in.mm_token_count
        with torch.no_grad():
            out = self._llm.generate(
                inputs_embeds=lm_in.inputs_embeds,
                attention_mask=lm_in.attention_mask,
                max_new_tokens=int(self.config.get("training", {}).get("max_new_tokens", 512)),
                do_sample=False,
            )
        gen = out[0]
        decoded = self._llm_tok.decode(gen, skip_special_tokens=True)
        return parse_rationale(decoded), mm_count

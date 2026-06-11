"""End-to-end multimodal emotion-reasoning pipeline (Feature 1 + 2 glue).

Flow (mirrors AffectGPT's inference_sample.py, but with ViViT/WavLM and an
auditable structured output):

    raw sample --> [ViViT | WavLM | OpenFace | Subtitle] encoders
               --> temporal alignment + parallel fusion
               --> AffectGPT-style multimodal prompt (<Audio><Video><Face><Subtitle>)
               --> Qwen2.5-7B  (or offline rule reasoner)
               --> StructuredRationale  --> audit
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .registry import registry
from .encoders import EncoderOutput  # noqa: F401  ensures encoders are registered
from .encoders import vivit_encoder, wavlm_encoder, openface_encoder, text_encoder  # noqa
from .fusion import ParallelFusion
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
}


@dataclass
class MultimodalSample:
    video: Optional[object] = None        # [T,H,W,C] frames or path
    audio: Optional[object] = None        # waveform or .wav path
    face: Optional[object] = None         # OpenFace AU/landmark [T,F] or .csv path
    subtitle: Optional[str] = None


@dataclass
class PipelineResult:
    prompt: str
    rationale: StructuredRationale
    audit: AuditReport
    encoders: Dict[str, str] = field(default_factory=dict)   # modality -> backend
    fused_shapes: Dict[str, list] = field(default_factory=dict)
    backend: str = "rule-reasoner"


class EmotionReasoningPipeline:
    def __init__(self, config: dict):
        m = config["model"]
        self.config = config
        self.common_dim = int(m.get("common_dim", 768))
        self.use_pretrained = bool(m.get("use_pretrained", False))
        n_tokens = int(m.get("fusion_tokens", 8))

        # Build encoders by name from the registry (config-swappable).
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

        self._llm = None
        self._llm_tok = None
        if self.use_pretrained:
            self._try_load_llm(m.get("llm_id", "Qwen/Qwen2.5-7B-Instruct"))

    def _try_load_llm(self, llm_id):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._llm_tok = AutoTokenizer.from_pretrained(llm_id)
            self._llm = AutoModelForCausalLM.from_pretrained(
                llm_id, torch_dtype="auto", device_map="auto").eval()
        except Exception as exc:
            print(f"[LLM] Qwen load failed ({exc}); using rule reasoner.")
            self._llm = None

    # ------------------------------------------------------------------ #
    def run(self, sample: MultimodalSample,
            user_message: str = DEFAULT_QUESTION) -> PipelineResult:
        encoded: List[EncoderOutput] = []
        backends: Dict[str, str] = {}
        if sample.audio is not None:
            o = self.audio_enc.encode(sample.audio); encoded.append(o); backends["audio"] = o.backend
        if sample.video is not None:
            o = self.video_enc.encode(sample.video); encoded.append(o); backends["video"] = o.backend
        if sample.face is not None:
            o = self.face_enc.encode(sample.face); encoded.append(o); backends["face"] = o.backend
        if sample.subtitle is not None:
            o = self.text_enc.encode(sample.subtitle); encoded.append(o); backends["text"] = o.backend
        if not encoded:
            raise ValueError("MultimodalSample has no modalities.")

        fused = self.fusion(encoded)
        available = [e.modality for e in encoded]

        # Interpretable digests for prompt + evidence + rule reasoner.
        digests = self._digests(sample)
        context = {m: d["observation"] for m, d in digests.items()}
        prompt = build_rationale_prompt(context, user_message, available)

        if self._llm is not None:
            rationale = self._llm_reason(prompt)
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
        )

    # ------------------------------------------------------------------ #
    def _digests(self, sample: MultimodalSample) -> Dict[str, dict]:
        out = {}
        if sample.audio is not None:
            d = perception.audio_digest(sample.audio);  out["audio"] = d if d else {}
        if sample.video is not None:
            d = perception.video_digest(sample.video);  out["video"] = d if d else {}
        if sample.face is not None:
            d = perception.face_digest(sample.face);     out["face"] = d if d else {}
        if sample.subtitle is not None:
            d = perception.text_digest(sample.subtitle); out["text"] = d if d else {}
        return {k: v for k, v in out.items() if v}

    def _rule_reason(self, digests: Dict[str, dict]) -> StructuredRationale:
        # Arousal/expressivity are *supporting* cues, not standalone categories;
        # they get attributed to the dominant recognised emotion so the
        # evidence chain stays clean (no dangling evidence).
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
        # attribute supporting cues (arousal/motion) to the dominant emotion
        for s in supporting:
            evidence.append(EvidenceItem(emotion=top, modality=s["modality"],
                                         observation=s["observation"]))
        # guarantee every recognised emotion has >=1 evidence item
        for emo in recognition:
            if not any(e.emotion == emo for e in evidence):
                src = next((e.modality for e in categorical if e.emotion == emo), "face")
                evidence.append(EvidenceItem(emo, src, "supporting categorical cue"))

        strategy = STRATEGY_BANK.get(top, STRATEGY_BANK["neutral"])
        return StructuredRationale(recognition=recognition, evidence=evidence,
                                   strategy=strategy,
                                   raw="(generated by offline rule reasoner)")

    def _llm_reason(self, prompt: str) -> StructuredRationale:
        msgs = [{"role": "user", "content": prompt}]
        text = self._llm_tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        inputs = self._llm_tok([text], return_tensors="pt").to(self._llm.device)
        with torch.no_grad():
            out = self._llm.generate(**inputs, max_new_tokens=512, do_sample=False)
        gen = out[0][inputs.input_ids.shape[1]:]
        decoded = self._llm_tok.decode(gen, skip_special_tokens=True)
        return parse_rationale(decoded)

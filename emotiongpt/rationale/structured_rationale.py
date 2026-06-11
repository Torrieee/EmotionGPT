"""Structured, auditable rationale (Feature 2).

We force the model to answer in three checkable stages instead of free text:

    Stage 1  Recognition       (识别)      -> the emotion label(s)
    Stage 2  Evidence          (证据归因)   -> per-emotion evidence, each tagged
                                              with the modality it came from
    Stage 3  Strategy          (策略建议)   -> a downstream interaction suggestion

Because every recognised emotion must point to concrete, modality-tagged
evidence, the output forms an *evidence chain* that a human (or a downstream
auditor) can verify. ``audit_rationale`` walks that chain and localises
problems (unsupported claims, dangling evidence, missing stages) -- useful for
output auditing in human-AI collaboration.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

VALID_MODALITIES = {"audio", "video", "face", "text"}

RATIONALE_SYSTEM_PROMPT = """You are an emotion-understanding assistant. You are given multimodal evidence \
from four streams: audio (WavLM), video (ViViT), face (OpenFace action units) and \
text (subtitle). Answer ONLY as JSON with this exact schema:

{
  "recognition": ["<emotion>", ...],          // stage 1: emotions present
  "evidence": [                                  // stage 2: one item per cue
     {"emotion": "<emotion>",
      "modality": "audio|video|face|text",
      "observation": "<what was observed in that modality>"}
  ],
  "strategy": "<stage 3: a concrete interaction/response suggestion>"
}

Rules:
- Every emotion in "recognition" MUST be supported by at least one "evidence" item.
- Every evidence "modality" MUST be one of: audio, video, face, text.
- Do not invent evidence from a modality that was not provided.
"""


@dataclass
class EvidenceItem:
    emotion: str
    modality: str
    observation: str


@dataclass
class StructuredRationale:
    recognition: List[str] = field(default_factory=list)
    evidence: List[EvidenceItem] = field(default_factory=list)
    strategy: str = ""
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "recognition": self.recognition,
            "evidence": [e.__dict__ for e in self.evidence],
            "strategy": self.strategy,
        }

    def render(self) -> str:
        lines = ["[Stage 1 | Recognition 识别]"]
        lines.append("  " + (", ".join(self.recognition) or "(none)"))
        lines.append("[Stage 2 | Evidence Attribution 证据归因]")
        for e in self.evidence:
            lines.append(f"  - {e.emotion} <= ({e.modality}) {e.observation}")
        lines.append("[Stage 3 | Strategy Suggestion 策略建议]")
        lines.append("  " + (self.strategy or "(none)"))
        return "\n".join(lines)


@dataclass
class AuditReport:
    ok: bool
    issues: List[str] = field(default_factory=list)
    coverage: float = 0.0            # fraction of recognised emotions with evidence
    used_modalities: List[str] = field(default_factory=list)

    def render(self) -> str:
        head = "AUDIT PASS" if self.ok else "AUDIT FAIL"
        out = [f"[{head}] evidence coverage={self.coverage:.0%} "
               f"modalities={self.used_modalities or '[]'}"]
        for i in self.issues:
            out.append(f"  ! {i}")
        return "\n".join(out)


def build_rationale_prompt(modality_context: Dict[str, str],
                           user_message: str,
                           available_modalities: List[str]) -> str:
    """Assemble an AffectGPT-style multimodal prompt with the 3-stage contract.

    ``modality_context`` maps a modality -> a short textual digest of its
    encoded signal (e.g. "high AU12 (smile)"), which stands in for the soft
    prompt tokens when calling a text-only LLM.
    """
    parts = [RATIONALE_SYSTEM_PROMPT, "", "### Provided evidence"]
    tag = {"audio": "<Audio>", "video": "<Video>",
           "face": "<Face>", "text": "<Subtitle>"}
    for m in available_modalities:
        digest = modality_context.get(m, "(features provided)")
        parts.append(f"{tag.get(m, m)} {digest}")
    parts.append("")
    parts.append(f"### Question\n{user_message}")
    parts.append("### Answer (JSON only)")
    return "\n".join(parts)


def parse_rationale(text: str) -> StructuredRationale:
    """Parse model output (JSON, possibly wrapped in prose) into a structure."""
    obj = _extract_json(text)
    if obj is None:
        return StructuredRationale(raw=text)
    evidence = []
    for e in obj.get("evidence", []) or []:
        if isinstance(e, dict):
            evidence.append(EvidenceItem(
                emotion=str(e.get("emotion", "")).strip().lower(),
                modality=str(e.get("modality", "")).strip().lower(),
                observation=str(e.get("observation", "")).strip(),
            ))
    recognition = [str(x).strip().lower() for x in obj.get("recognition", []) or []]
    return StructuredRationale(
        recognition=recognition,
        evidence=evidence,
        strategy=str(obj.get("strategy", "")).strip(),
        raw=text,
    )


def audit_rationale(r: StructuredRationale,
                    available_modalities: Optional[List[str]] = None) -> AuditReport:
    """Verify the evidence chain and localise problems."""
    issues: List[str] = []
    avail = set(available_modalities or VALID_MODALITIES)

    if not r.recognition:
        issues.append("stage 1 empty: no emotion recognised")
    if not r.evidence:
        issues.append("stage 2 empty: no evidence provided")
    if not r.strategy:
        issues.append("stage 3 empty: no strategy suggestion")

    supported = {e.emotion for e in r.evidence}
    unsupported = [emo for emo in r.recognition if emo not in supported]
    for emo in unsupported:
        issues.append(f"unsupported claim: '{emo}' has no evidence (stage1->stage2 broken)")

    for e in r.evidence:
        if e.modality not in VALID_MODALITIES:
            issues.append(f"invalid modality '{e.modality}' for evidence on '{e.emotion}'")
        elif e.modality not in avail:
            issues.append(f"hallucinated modality: '{e.modality}' was not provided "
                          f"(evidence on '{e.emotion}')")
        if e.emotion not in r.recognition and e.emotion:
            issues.append(f"dangling evidence: '{e.emotion}' cited but not in recognition")

    coverage = 0.0
    if r.recognition:
        coverage = sum(1 for emo in r.recognition if emo in supported) / len(r.recognition)
    used = sorted({e.modality for e in r.evidence if e.modality in VALID_MODALITIES})
    return AuditReport(ok=len(issues) == 0, issues=issues,
                       coverage=coverage, used_modalities=used)


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    # try direct, then the first {...} block
    for candidate in (text, _first_brace_block(text)):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return None


def _first_brace_block(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None

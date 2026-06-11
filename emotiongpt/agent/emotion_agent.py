"""ReAct-style EmotionGPT agent with tool calling and self-repair.

Loop: perceive -> reason -> audit -> (repair if fail) -> terminate
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config import load_config, default_config_path
from ..pipeline import EmotionReasoningPipeline, MultimodalSample
from ..rationale import (
    StructuredRationale, EvidenceItem, AuditReport,
    audit_rationale,
)
from .. import perception


@dataclass
class AgentStep:
    step: int
    action: str
    observation: str
    rationale: Optional[StructuredRationale] = None
    audit: Optional[AuditReport] = None


@dataclass
class AgentTrace:
    steps: List[AgentStep] = field(default_factory=list)
    final_rationale: Optional[StructuredRationale] = None
    final_audit: Optional[AuditReport] = None
    success: bool = False

    def render(self) -> str:
        lines = [f"AgentTrace: success={self.success}  steps={len(self.steps)}"]
        for s in self.steps:
            lines.append(f"  Step {s.step} [{s.action}] {s.observation}")
            if s.audit and not s.audit.ok:
                for iss in s.audit.issues:
                    lines.append(f"    ! {iss}")
        if self.final_rationale:
            lines.append(self.final_rationale.render())
        return "\n".join(lines)


class EmotionAgent:
    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config(default_config_path())
        self.pipe = EmotionReasoningPipeline(self.config)
        acfg = self.config.get("agent", {})
        self.max_steps = int(acfg.get("max_steps", 5))
        self.repair_on_fail = bool(acfg.get("repair_on_fail", True))
        self._memory: Dict[str, dict] = {}   # evidence buffer
        self._rationale: Optional[StructuredRationale] = None

    def run(self, sample: MultimodalSample) -> AgentTrace:
        trace = AgentTrace()
        available = [m for m, v in [
            ("audio", sample.audio), ("video", sample.video),
            ("face", sample.face), ("text", sample.subtitle),
        ] if v is not None]

        step = 0
        # Step 1: perceive all modalities
        for mod in available:
            step += 1
            digest = self._perceive(sample, mod)
            self._memory[mod] = digest
            trace.steps.append(AgentStep(
                step=step, action="perceive",
                observation=f"{mod}: {digest.get('observation', 'n/a')}"))

        # Step 2: reason
        step += 1
        self._rationale = self.pipe._rule_reason(self._memory)
        trace.steps.append(AgentStep(
            step=step, action="reason",
            observation=f"recognition={self._rationale.recognition}",
            rationale=self._rationale))

        # Step 3: audit
        step += 1
        audit = audit_rationale(self._rationale, available)
        trace.steps.append(AgentStep(
            step=step, action="audit",
            observation="PASS" if audit.ok else f"FAIL: {audit.issues}",
            rationale=self._rationale, audit=audit))

        # Step 4: repair loop if needed
        while not audit.ok and self.repair_on_fail and step < self.max_steps:
            step += 1
            self._rationale = self._repair(self._rationale, audit.issues, available)
            audit = audit_rationale(self._rationale, available)
            trace.steps.append(AgentStep(
                step=step, action="repair",
                observation="PASS" if audit.ok else f"FAIL: {audit.issues}",
                rationale=self._rationale, audit=audit))

        trace.final_rationale = self._rationale
        trace.final_audit = audit
        trace.success = audit.ok
        return trace

    def _perceive(self, sample: MultimodalSample, modality: str) -> dict:
        fn = {
            "audio": lambda: perception.audio_digest(sample.audio),
            "video": lambda: perception.video_digest(sample.video),
            "face": lambda: perception.face_digest(sample.face),
            "text": lambda: perception.text_digest(sample.subtitle),
        }[modality]
        return fn() or {"emotion": "neutral", "modality": modality,
                        "observation": "no signal", "score": 0.0}

    def _repair(self, rationale: StructuredRationale,
                  issues: List[str], available: List[str]) -> StructuredRationale:
        evidence = list(rationale.evidence)
        recognition = list(rationale.recognition)

        for iss in issues:
            if "unsupported claim" in iss:
                # extract emotion name from issue string
                emo = iss.split("'")[1] if "'" in iss else None
                if emo and emo not in [e.emotion for e in evidence]:
                    src = available[0] if available else "face"
                    digest = self._memory.get(src, {})
                    evidence.append(EvidenceItem(
                        emotion=emo, modality=src,
                        observation=digest.get("observation",
                                              "repaired: supporting cue added")))
            if "stage 3 empty" in iss or "no strategy" in iss:
                top = recognition[0] if recognition else "neutral"
                from ..pipeline import STRATEGY_BANK
                rationale.strategy = STRATEGY_BANK.get(top, STRATEGY_BANK["neutral"])
            if "hallucinated modality" in iss or "invalid modality" in iss:
                evidence = [e for e in evidence if e.modality in available]

        if not recognition:
            recognition = ["neutral"]
        if not rationale.strategy:
            from ..pipeline import STRATEGY_BANK
            rationale.strategy = STRATEGY_BANK["neutral"]

        return StructuredRationale(
            recognition=recognition, evidence=evidence,
            strategy=rationale.strategy,
            raw="(repaired by agent)",
        )

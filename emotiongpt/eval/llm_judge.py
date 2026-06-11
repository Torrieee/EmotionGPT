"""LLM-as-judge for rationale quality (offline rubric-based fallback).

Rubric dimensions:
  - faithfulness: evidence matches provided modalities
  - coverage: all recognised emotions have evidence
  - actionability: strategy is concrete
"""

from dataclasses import dataclass
from typing import List, Optional

from ..rationale import StructuredRationale, AuditReport


@dataclass
class JudgeScore:
    faithfulness: float
    coverage: float
    actionability: float
    overall: float
    notes: List[str]

    def render(self) -> str:
        return (f"JudgeScore: overall={self.overall:.2f}  "
                f"faithfulness={self.faithfulness:.2f}  "
                f"coverage={self.coverage:.2f}  "
                f"actionability={self.actionability:.2f}")


class LLMJudge:
    """Offline rubric judge.  Swap ``_llm_score`` for a real LLM API when available."""

    def score(self, rationale: StructuredRationale,
              audit: AuditReport,
              available_modalities: List[str]) -> JudgeScore:
        notes = []
        faithfulness = 1.0
        for e in rationale.evidence:
            if e.modality not in available_modalities:
                faithfulness -= 0.25
                notes.append(f"faithfulness penalty: modality '{e.modality}' not provided")
        faithfulness = max(0.0, faithfulness)

        coverage = audit.coverage

        actionability = 0.0
        if rationale.strategy and len(rationale.strategy) > 20:
            actionability = 0.8
            if any(kw in rationale.strategy.lower()
                   for kw in ("acknowledge", "mirror", "offer", "de-escalate",
                              "reassure", "validate", "confirm")):
                actionability = 1.0
        else:
            notes.append("actionability penalty: strategy too short or missing")

        overall = 0.4 * faithfulness + 0.35 * coverage + 0.25 * actionability
        return JudgeScore(
            faithfulness=round(faithfulness, 3),
            coverage=round(coverage, 3),
            actionability=round(actionability, 3),
            overall=round(overall, 3),
            notes=notes,
        )

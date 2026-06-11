"""Systematic evaluation harness for EmotionGPT.

Metrics:
  - audit_pass_rate: fraction of outputs passing the auditor
  - evidence_coverage: mean evidence coverage across samples
  - hallucination_rate: fraction with invalid/hallucinated modalities
  - recognition_f1: overlap F1 vs gold labels (synthetic gold)
  - oov_routing_accuracy: long-tail words routed to expected cluster family
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config import load_config, default_config_path
from ..pipeline import EmotionReasoningPipeline
from ..rationale import audit_rationale
from ..longtail import OVEmotionSpace
from ..data.synthetic import make_sample


@dataclass
class SampleEval:
    profile: str
    recognition: List[str]
    audit_ok: bool
    evidence_coverage: float
    hallucination: bool
    issues: List[str] = field(default_factory=list)


@dataclass
class EvalReport:
    n_samples: int
    audit_pass_rate: float
    mean_evidence_coverage: float
    hallucination_rate: float
    recognition_f1: float
    oov_routing_accuracy: float
    samples: List[SampleEval] = field(default_factory=list)
    oov_details: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "audit_pass_rate": round(self.audit_pass_rate, 4),
            "mean_evidence_coverage": round(self.mean_evidence_coverage, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "recognition_f1": round(self.recognition_f1, 4),
            "oov_routing_accuracy": round(self.oov_routing_accuracy, 4),
            "samples": [s.__dict__ for s in self.samples],
            "oov_details": self.oov_details,
        }

    def render(self) -> str:
        lines = [
            f"EvalReport ({self.n_samples} samples)",
            f"  audit_pass_rate       = {self.audit_pass_rate:.0%}",
            f"  mean_evidence_coverage= {self.mean_evidence_coverage:.0%}",
            f"  hallucination_rate    = {self.hallucination_rate:.0%}",
            f"  recognition_f1        = {self.recognition_f1:.2f}",
            f"  oov_routing_accuracy  = {self.oov_routing_accuracy:.0%}",
        ]
        for s in self.samples:
            status = "PASS" if s.audit_ok else "FAIL"
            lines.append(f"  [{status}] {s.profile}: {s.recognition} "
                         f"(coverage={s.evidence_coverage:.0%})")
        return "\n".join(lines)


_GOLD = {
    "happy": {"happy", "positive"},
    "sad": {"sad", "negative"},
    "angry": {"angry", "negative"},
    "surprise": {"surprise"},
    "disgust": {"disgust"},
}

_OOV_EXPECTED = {
    "bittersweet": "bittersweet",
    "vindicated": "embarrassed",
    "overwhelmed": "shocked",
}


class EvalHarness:
    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config(default_config_path())
        self.pipe = EmotionReasoningPipeline(self.config)

    def run(self, profiles: List[str] = None) -> EvalReport:
        profiles = profiles or ["happy", "sad", "angry", "surprise", "disgust"]
        sample_evals: List[SampleEval] = []

        for i, profile in enumerate(profiles):
            res = self.pipe.run(make_sample(profile, seed=i))
            audit = res.audit
            hallucination = any("hallucinated" in iss or "invalid modality" in iss
                                for iss in audit.issues)
            sample_evals.append(SampleEval(
                profile=profile,
                recognition=res.rationale.recognition,
                audit_ok=audit.ok,
                evidence_coverage=audit.coverage,
                hallucination=hallucination,
                issues=audit.issues,
            ))

        n = len(sample_evals)
        oov_acc, oov_details = self._eval_oov()

        tp = fp = fn = 0
        for se in sample_evals:
            gold = _GOLD.get(se.profile, set())
            pred = set(se.recognition)
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

        return EvalReport(
            n_samples=n,
            audit_pass_rate=sum(s.audit_ok for s in sample_evals) / n,
            mean_evidence_coverage=sum(s.evidence_coverage for s in sample_evals) / n,
            hallucination_rate=sum(s.hallucination for s in sample_evals) / n,
            recognition_f1=f1,
            oov_routing_accuracy=oov_acc,
            samples=sample_evals,
            oov_details=oov_details,
        )

    def _eval_oov(self):
        lt = self.config.get("longtail", {})
        csv = lt.get("emotion_wheel_csv", "data/emotion_vocab.csv")
        import os
        if not os.path.isabs(csv):
            base = os.path.dirname(default_config_path())
            csv = os.path.normpath(os.path.join(base, csv))
        space = OVEmotionSpace(
            num_clusters=int(lt.get("num_clusters", 24)),
            embed_dim=int(lt.get("embed_dim", 128)),
            seed=int(lt.get("seed", 42)),
        ).build(csv)

        correct = 0
        details = []
        for word, expected_proto in _OOV_EXPECTED.items():
            exp = space.explain_assignment(word)
            hit = exp["prototype"] == expected_proto
            correct += int(hit)
            details.append({**exp, "expected": expected_proto, "hit": hit})
        return correct / len(_OOV_EXPECTED), details

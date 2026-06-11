"""Systematic evaluation harness for EmotionGPT."""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config import load_config, default_config_path
from ..pipeline import EmotionReasoningPipeline
from ..rationale import audit_rationale
from ..longtail import OVEmotionSpace
from ..data.synthetic import make_sample
from ..data.rationale_targets import canonical_emotion
from .metrics import war_uar_f1, primary_prediction


@dataclass
class SampleEval:
    profile: str
    recognition: List[str]
    audit_ok: bool
    evidence_coverage: float
    hallucination: bool
    gold_label: Optional[str] = None
    pred_label: Optional[str] = None
    issues: List[str] = field(default_factory=list)


@dataclass
class EvalReport:
    n_samples: int
    audit_pass_rate: float
    mean_evidence_coverage: float
    hallucination_rate: float
    recognition_f1: float
    oov_routing_accuracy: float
    war: float = 0.0
    uar: float = 0.0
    weighted_f1: float = 0.0
    samples: List[SampleEval] = field(default_factory=list)
    oov_details: List[dict] = field(default_factory=list)
    classification: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "audit_pass_rate": round(self.audit_pass_rate, 4),
            "mean_evidence_coverage": round(self.mean_evidence_coverage, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "recognition_f1": round(self.recognition_f1, 4),
            "oov_routing_accuracy": round(self.oov_routing_accuracy, 4),
            "war": round(self.war, 4),
            "uar": round(self.uar, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "classification": self.classification,
            "samples": [s.__dict__ for s in self.samples],
            "oov_details": self.oov_details,
        }

    def render(self) -> str:
        lines = [
            f"EvalReport ({self.n_samples} samples)",
            f"  WAR (weighted acc)    = {self.war:.0%}",
            f"  UAR (unweighted acc)  = {self.uar:.0%}",
            f"  weighted-F1           = {self.weighted_f1:.2f}",
            f"  audit_pass_rate       = {self.audit_pass_rate:.0%}",
            f"  mean_evidence_coverage= {self.mean_evidence_coverage:.0%}",
            f"  hallucination_rate    = {self.hallucination_rate:.0%}",
            f"  recognition_f1        = {self.recognition_f1:.2f}",
            f"  oov_routing_accuracy  = {self.oov_routing_accuracy:.0%}",
        ]
        for s in self.samples[:10]:
            status = "PASS" if s.audit_ok else "FAIL"
            lines.append(f"  [{status}] {s.profile}: pred={s.pred_label} gold={s.gold_label}")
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
        self.pipe = EmotionReasoningPipeline(self.config, load_llm=False)

    def run(self, profiles: List[str] = None) -> EvalReport:
        profiles = profiles or ["happy", "sad", "angry", "surprise", "disgust"]
        sample_evals: List[SampleEval] = []

        for i, profile in enumerate(profiles):
            res = self.pipe.run(make_sample(profile, seed=i))
            audit = res.audit
            hallucination = any("hallucinated" in iss or "invalid modality" in iss
                                for iss in audit.issues)
            pred = primary_prediction(res.rationale.recognition)
            sample_evals.append(SampleEval(
                profile=profile,
                recognition=res.rationale.recognition,
                audit_ok=audit.ok,
                evidence_coverage=audit.coverage,
                hallucination=hallucination,
                gold_label=profile,
                pred_label=pred,
                issues=audit.issues,
            ))

        return self._finalize(sample_evals)

    def run_manifest(self, split: str = "test",
                     dataset: str = "meld",
                     manifest_path: Optional[str] = None) -> EvalReport:
        from ..data.meld import MELDDataset, record_to_sample, default_manifest_path
        path = manifest_path or default_manifest_path()
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Manifest not found: {path}. Run scripts/prepare_meld.py")
        ds = MELDDataset(path, split=split)
        sample_evals: List[SampleEval] = []
        for rec in ds.records:
            res = self.pipe.run(record_to_sample(rec))
            audit = res.audit
            hallucination = any("hallucinated" in iss for iss in audit.issues)
            gold = canonical_emotion(rec.emotion, dataset=dataset)
            pred = primary_prediction(res.rationale.recognition)
            sample_evals.append(SampleEval(
                profile=rec.sample_id,
                recognition=res.rationale.recognition,
                audit_ok=audit.ok,
                evidence_coverage=audit.coverage,
                hallucination=hallucination,
                gold_label=gold,
                pred_label=pred,
                issues=audit.issues,
            ))
        return self._finalize(sample_evals, dataset=dataset)

    def _finalize(self, sample_evals: List[SampleEval],
                  dataset: str = "synthetic") -> EvalReport:
        n = len(sample_evals)
        oov_acc, oov_details = self._eval_oov()

        tp = fp = fn = 0
        y_true, y_pred = [], []
        for se in sample_evals:
            if se.gold_label and se.pred_label:
                y_true.append(se.gold_label)
                y_pred.append(se.pred_label)
            gold = _GOLD.get(se.profile, {se.gold_label} if se.gold_label else set())
            pred = set(se.recognition)
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

        cls = war_uar_f1(y_true, y_pred) if y_true else {"war": 0, "uar": 0, "weighted_f1": 0}

        return EvalReport(
            n_samples=n,
            audit_pass_rate=sum(s.audit_ok for s in sample_evals) / max(n, 1),
            mean_evidence_coverage=sum(s.evidence_coverage for s in sample_evals) / max(n, 1),
            hallucination_rate=sum(s.hallucination for s in sample_evals) / max(n, 1),
            recognition_f1=f1,
            oov_routing_accuracy=oov_acc,
            war=cls["war"],
            uar=cls["uar"],
            weighted_f1=cls["weighted_f1"],
            classification=cls,
            samples=sample_evals,
            oov_details=oov_details,
        )

    def _eval_oov(self):
        lt = self.config.get("longtail", {})
        csv = lt.get("emotion_wheel_csv", "data/emotion_vocab.csv")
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

"""MER-style classification metrics: WAR, UAR, weighted-F1."""

from collections import Counter
from typing import Dict, List, Sequence, Tuple


def _per_class_recall(y_true: Sequence[str], y_pred: Sequence[str],
                      labels: List[str]) -> Dict[str, float]:
    recalls = {}
    for lab in labels:
        mask = [t == lab for t in y_true]
        n = sum(mask)
        if n == 0:
            recalls[lab] = 0.0
            continue
        correct = sum(1 for t, p, m in zip(y_true, y_pred, mask) if m and p == lab)
        recalls[lab] = correct / n
    return recalls


def war_uar_f1(y_true: List[str], y_pred: List[str],
               labels: List[str] = None) -> Dict[str, float]:
    """WAR = overall accuracy; UAR = macro-averaged recall; F1 = weighted F1."""
    if not y_true:
        return {"war": 0.0, "uar": 0.0, "weighted_f1": 0.0, "accuracy": 0.0}
    labels = labels or sorted(set(y_true) | set(y_pred))
    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    war = correct / n

    recalls = _per_class_recall(y_true, y_pred, labels)
    present = [lab for lab in labels if any(t == lab for t in y_true)]
    uar = sum(recalls[lab] for lab in present) / max(len(present), 1)

    # weighted F1
    f1s = []
    weights = []
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        support = sum(1 for t in y_true if t == lab)
        f1s.append(f1)
        weights.append(support)
    total_w = sum(weights)
    weighted_f1 = sum(f * w for f, w in zip(f1s, weights)) / total_w if total_w else 0.0

    return {
        "war": round(war, 4),
        "uar": round(uar, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(war, 4),
        "per_class_recall": {k: round(v, 4) for k, v in recalls.items()},
    }


def primary_prediction(recognition: List[str]) -> str:
    return recognition[0] if recognition else "neutral"

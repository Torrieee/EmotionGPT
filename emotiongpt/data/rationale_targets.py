"""Build gold StructuredRationale JSON targets from emotion labels + digests."""

import json
from typing import Dict, List, Optional

from ..pipeline import MultimodalSample, STRATEGY_BANK
from ..rationale import StructuredRationale, EvidenceItem
from .. import perception

MELD_TO_CANONICAL = {
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "surprise": "surprise",
}

IEMOCAP_TO_CANONICAL = {
    "ang": "angry",
    "hap": "happy",
    "neu": "neutral",
    "sad": "sad",
    "exc": "happy",
    "fru": "angry",
    "fea": "fear",
    "sur": "surprise",
    "dis": "disgust",
    "oth": "neutral",
}


def canonical_emotion(label: str, dataset: str = "meld") -> str:
    key = label.strip().lower()
    if dataset == "iemocap":
        return IEMOCAP_TO_CANONICAL.get(key, key)
    return MELD_TO_CANONICAL.get(key, key)


def digests_from_sample(sample: MultimodalSample) -> Dict[str, dict]:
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


def build_gold_rationale(sample: MultimodalSample,
                         label: str,
                         dataset: str = "meld") -> StructuredRationale:
    emo = canonical_emotion(label, dataset=dataset)
    digests = digests_from_sample(sample)
    evidence: List[EvidenceItem] = []
    for mod, d in digests.items():
        evidence.append(EvidenceItem(
            emotion=emo,
            modality=mod,
            observation=d["observation"],
        ))
    if not evidence:
        evidence.append(EvidenceItem(emo, "text", f"utterance labeled as {label}"))
    strategy = STRATEGY_BANK.get(emo, STRATEGY_BANK["neutral"])
    recognition = [emo]
    if emo in ("happy", "sad", "angry", "fear", "disgust", "surprise"):
        polarity = "positive" if emo == "happy" else "negative" if emo in ("sad", "angry", "fear", "disgust") else None
        if polarity and any(d.get("emotion") == polarity for d in digests.values()):
            recognition.append(polarity)
    return StructuredRationale(
        recognition=recognition[:2],
        evidence=evidence,
        strategy=strategy,
    )


def gold_json_from_sample(sample: MultimodalSample,
                          label: str,
                          dataset: str = "meld") -> str:
    return json.dumps(
        build_gold_rationale(sample, label, dataset=dataset).to_dict(),
        ensure_ascii=False,
    )


def profile_to_target_json(profile: str) -> str:
    """Synthetic gold targets (legacy smoke path)."""
    from .synthetic import make_sample
    sample = make_sample(profile)
    mapping = {
        "happy": "joy",
        "sad": "sadness",
        "angry": "anger",
        "surprise": "surprise",
        "disgust": "disgust",
    }
    return gold_json_from_sample(sample, mapping.get(profile, profile), dataset="meld")

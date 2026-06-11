"""MELD dataset loader (manifest-based)."""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from ..pipeline import MultimodalSample
from .rationale_targets import gold_json_from_sample


MELD_EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]


@dataclass
class MELDRecord:
    sample_id: str
    emotion: str
    subtitle: str
    video: Optional[str] = None
    audio: Optional[str] = None
    face: Optional[str] = None
    split: str = "train"


def default_manifest_path() -> str:
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "data", "meld", "manifest.json")


def load_manifest(path: Optional[str] = None) -> Dict:
    path = path or default_manifest_path()
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def records_from_manifest(manifest: Dict, split: Optional[str] = None) -> List[MELDRecord]:
    out: List[MELDRecord] = []
    for row in manifest.get("samples", []):
        if split and row.get("split") != split:
            continue
        out.append(MELDRecord(
            sample_id=row["sample_id"],
            emotion=row["emotion"],
            subtitle=row.get("subtitle", ""),
            video=row.get("video"),
            audio=row.get("audio"),
            face=row.get("face"),
            split=row.get("split", "train"),
        ))
    return out


def record_to_sample(rec: MELDRecord) -> MultimodalSample:
    video = rec.video
    if video and os.path.isfile(video) and video.endswith(".pt"):
        video = torch.load(video, map_location="cpu")
    return MultimodalSample(
        video=video,
        audio=rec.audio,
        face=rec.face,
        subtitle=rec.subtitle,
        label=rec.emotion,
        sample_id=rec.sample_id,
    )


class MELDDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_path: Optional[str] = None, split: str = "train"):
        manifest = load_manifest(manifest_path)
        self.records = records_from_manifest(manifest, split=split)
        self.dataset_name = manifest.get("dataset", "meld")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        sample = record_to_sample(rec)
        target = gold_json_from_sample(sample, rec.emotion, dataset="meld")
        return sample, target, rec.emotion

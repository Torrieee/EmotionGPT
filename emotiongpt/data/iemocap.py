"""IEMOCAP dataset loader (manifest-based, same schema as MELD)."""

import os
from typing import List, Optional

import torch

from ..pipeline import MultimodalSample
from .meld import MELDRecord, load_manifest, records_from_manifest
from .rationale_targets import gold_json_from_sample


IEMOCAP_EMOTIONS = ["ang", "hap", "neu", "sad", "exc", "fru", "fea", "sur", "dis", "oth"]


def default_manifest_path() -> str:
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "data", "iemocap", "manifest.json")


class IEMOCAPDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_path: Optional[str] = None, split: str = "train"):
        path = manifest_path or default_manifest_path()
        manifest = load_manifest(path)
        self.records: List[MELDRecord] = records_from_manifest(manifest, split=split)
        self.dataset_name = "iemocap"

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        video = rec.video
        if video and os.path.isfile(video) and str(video).endswith(".pt"):
            video = torch.load(video, map_location="cpu")
        sample = MultimodalSample(
            video=video,
            audio=rec.audio,
            face=rec.face,
            subtitle=rec.subtitle,
            label=rec.emotion,
            sample_id=rec.sample_id,
        )
        target = gold_json_from_sample(sample, rec.emotion, dataset="iemocap")
        return sample, target, rec.emotion

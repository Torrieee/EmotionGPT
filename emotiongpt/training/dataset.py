"""Training datasets: synthetic (smoke), MELD, IEMOCAP."""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from ..pipeline import MultimodalSample
from ..data.synthetic import make_sample
from ..data.rationale_targets import profile_to_target_json, gold_json_from_sample


@dataclass
class TrainExample:
    sample: MultimodalSample
    profile: str
    target_json: str
    gold_label: Optional[str] = None


_PROFILES = ["happy", "sad", "angry", "happy", "sad", "angry",
             "happy", "sad", "angry", "happy"]


class EmotionTrainDataset(torch.utils.data.Dataset):
    """Synthetic dataset for CPU smoke training."""

    def __init__(self, profiles: List[str] = None):
        self.profiles = profiles or _PROFILES
        self.source = "synthetic"

    def __len__(self):
        return len(self.profiles)

    def __getitem__(self, idx: int) -> TrainExample:
        profile = self.profiles[idx]
        return TrainExample(
            sample=make_sample(profile, seed=idx),
            profile=profile,
            target_json=profile_to_target_json(profile),
            gold_label=profile,
        )


class ManifestTrainDataset(torch.utils.data.Dataset):
    """MELD or IEMOCAP manifest-backed dataset."""

    def __init__(self, dataset: str = "meld", split: str = "train",
                 manifest_path: Optional[str] = None):
        self.dataset = dataset
        self.split = split
        if dataset == "iemocap":
            from ..data.iemocap import IEMOCAPDataset, default_manifest_path
            path = manifest_path or default_manifest_path()
            self._inner = IEMOCAPDataset(path, split=split)
        else:
            from ..data.meld import MELDDataset, default_manifest_path
            path = manifest_path or default_manifest_path()
            self._inner = MELDDataset(path, split=split)
        self.source = dataset

    def __len__(self):
        return len(self._inner)

    def __getitem__(self, idx: int) -> TrainExample:
        sample, target, label = self._inner[idx]
        return TrainExample(
            sample=sample,
            profile=label,
            target_json=target,
            gold_label=label,
        )


def build_train_dataset(config: dict) -> torch.utils.data.Dataset:
    dcfg = config.get("data", {})
    source = dcfg.get("source", "synthetic")
    if source == "synthetic":
        return EmotionTrainDataset(dcfg.get("profiles"))
    return ManifestTrainDataset(
        dataset=source,
        split=dcfg.get("split", "train"),
        manifest_path=dcfg.get("manifest_path"),
    )


def collate_batch(examples: List[TrainExample]) -> Dict:
    return {
        "samples": [e.sample for e in examples],
        "profiles": [e.profile for e in examples],
        "target_jsons": [e.target_json for e in examples],
        "gold_labels": [e.gold_label for e in examples],
    }

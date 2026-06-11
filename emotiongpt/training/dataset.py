"""Training dataset: synthetic multimodal samples -> structured JSON targets.

For a full run, replace ``_SYNTHETIC`` with real MER samples.  The schema and
collate logic stay the same.
"""

import json
from dataclasses import dataclass
from typing import Dict, List

import torch

from ..pipeline import MultimodalSample
from ..rationale import StructuredRationale, EvidenceItem
from ..data.synthetic import make_sample


@dataclass
class TrainExample:
    sample: MultimodalSample
    profile: str
    target_json: str


def _profile_to_target(profile: str) -> str:
    """Deterministic gold JSON for synthetic training labels."""
    targets = {
        "happy": StructuredRationale(
            recognition=["happy", "positive"],
            evidence=[
                EvidenceItem("happy", "face", "cheek raiser AU06 active"),
                EvidenceItem("positive", "text", "positive subtitle cues"),
                EvidenceItem("happy", "audio", "elevated vocal energy"),
            ],
            strategy="Mirror the positive tone and keep the interaction encouraging.",
        ),
        "sad": StructuredRationale(
            recognition=["sad", "negative"],
            evidence=[
                EvidenceItem("sad", "face", "inner-brow raiser AU01 active"),
                EvidenceItem("negative", "text", "negative/uncertainty subtitle cues"),
            ],
            strategy="Acknowledge the feeling and offer supportive options.",
        ),
        "angry": StructuredRationale(
            recognition=["angry", "negative"],
            evidence=[
                EvidenceItem("angry", "face", "brow lowerer AU04 active"),
                EvidenceItem("negative", "text", "negative subtitle cues"),
                EvidenceItem("angry", "audio", "elevated vocal energy"),
            ],
            strategy="De-escalate: acknowledge frustration before proposing solutions.",
        ),
    }
    r = targets.get(profile, targets["happy"])
    return json.dumps(r.to_dict(), ensure_ascii=False)


_PROFILES = ["happy", "sad", "angry", "happy", "sad", "angry",
             "happy", "sad", "angry", "happy"]


class EmotionTrainDataset(torch.utils.data.Dataset):
    def __init__(self, profiles: List[str] = None):
        self.profiles = profiles or _PROFILES

    def __len__(self):
        return len(self.profiles)

    def __getitem__(self, idx: int) -> TrainExample:
        profile = self.profiles[idx]
        return TrainExample(
            sample=make_sample(profile, seed=idx),
            profile=profile,
            target_json=_profile_to_target(profile),
        )


def collate_batch(examples: List[TrainExample]) -> Dict:
    return {
        "samples": [e.sample for e in examples],
        "profiles": [e.profile for e in examples],
        "target_jsons": [e.target_json for e in examples],
    }

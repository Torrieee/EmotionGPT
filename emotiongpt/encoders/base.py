"""Common encoder interface.

Every modality encoder returns a temporal sequence of features shaped
``[T, H]`` (T time steps, H hidden size), matching AffectGPT's convention where
``encoder.forward(...)`` yields ``[b, t, h]``. We drop the batch dim here to keep
the single-sample reasoning pipeline readable; the temporal fusion module
re-batches when handing features to the LLM projection.

To stay runnable offline (no multi-GB weight downloads), each encoder has two
paths:
  * ``use_pretrained=True``  -> load the real HuggingFace backbone.
  * ``use_pretrained=False`` -> a small, deterministic ``nn.Module`` fallback
    that produces correctly-shaped embeddings so the whole pipeline can be
    smoke-tested on CPU.
"""

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class EncoderOutput:
    """Output of a single modality encoder."""
    features: torch.Tensor          # [T, H]
    modality: str                   # "video" | "audio" | "face" | "text"
    backend: str                    # "pretrained:<id>" or "fallback"
    meta: dict = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return int(self.features.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.features.shape[-1])


class ModalityEncoder(nn.Module):
    """Base class for all modality encoders."""

    modality: str = "base"

    def __init__(self, hidden_size: int, backend: str = "fallback"):
        super().__init__()
        self.hidden_size = hidden_size
        self.backend = backend

    def encode(self, raw, meta: Optional[dict] = None) -> EncoderOutput:
        feats = self.forward(raw)
        if feats.dim() == 3:          # [B, T, H] -> [T, H] (single sample)
            feats = feats[0]
        return EncoderOutput(
            features=feats,
            modality=self.modality,
            backend=self.backend,
            meta=meta or {},
        )

    def forward(self, raw) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

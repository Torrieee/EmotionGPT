"""Temporal alignment + parallel multimodal fusion (Feature 1).

Each encoder emits a sequence at its own native rate (ViViT clip tokens, WavLM
~50 Hz audio frames, OpenFace per-video-frame AUs, subtitle sentences). Before
the LLM can attend over them jointly we:

  1. Temporal alignment - resample every stream to a shared length L so
     time index i refers to the same moment across modalities.
  2. Parallel projection - project each modality into one common dimension
     and stamp it with a learned modality embedding.

This produces soft-prompt tokens per modality for the language backbone.
"""

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoders.base import EncoderOutput

MODALITIES = ["audio", "video", "face", "text"]


@dataclass
class FusedModalities:
    aligned: Dict[str, torch.Tensor]
    tokens: Dict[str, torch.Tensor]
    common_dim: int
    target_len: int


class TemporalAligner(nn.Module):
    """Resample variable-length modality streams onto a common time grid."""

    def __init__(self, target_len: int = 16, method: str = "linear"):
        super().__init__()
        self.target_len = target_len
        self.method = method

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        x = seq.transpose(0, 1).unsqueeze(0)
        mode = "linear" if self.method == "linear" else "nearest"
        kw = {"align_corners": False} if mode == "linear" else {}
        x = F.interpolate(x, size=self.target_len, mode=mode, **kw)
        return x.squeeze(0).transpose(0, 1)


class ParallelFusion(nn.Module):
    """Project each modality into a shared space and emit LLM-ready tokens."""

    def __init__(self, common_dim: int = 768, target_len: int = 16,
                 fusion_tokens: int = 8, align_method: str = "linear"):
        super().__init__()
        self.common_dim = common_dim
        self.target_len = target_len
        self.fusion_tokens = fusion_tokens
        self.aligner = TemporalAligner(target_len, align_method)
        self.proj = nn.ModuleDict()
        self.modality_emb = nn.Parameter(
            torch.randn(len(MODALITIES), common_dim,
                        generator=torch.Generator().manual_seed(7)) * 0.02
        )
        self.cross = nn.MultiheadAttention(common_dim, num_heads=4,
                                           batch_first=True)

    def _get_proj(self, modality: str, in_dim: int) -> nn.Linear:
        key = f"{modality}_{in_dim}"
        if key not in self.proj:
            layer = nn.Linear(in_dim, self.common_dim)
            with torch.no_grad():
                gen = torch.Generator().manual_seed(hash(key) % (2**31))
                for p in layer.parameters():
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.02)
            self.proj[key] = layer
        return self.proj[key]

    @torch.no_grad()
    def forward(self, encoded: List[EncoderOutput]) -> FusedModalities:
        aligned: Dict[str, torch.Tensor] = {}
        for enc in encoded:
            proj = self._get_proj(enc.modality, enc.hidden_size)
            x = proj(enc.features)
            x = self.aligner(x)
            m_idx = MODALITIES.index(enc.modality)
            x = x + self.modality_emb[m_idx]
            aligned[enc.modality] = x

        if len(aligned) > 1:
            stack = torch.cat([aligned[m] for m in aligned], dim=0).unsqueeze(0)
            ctx, _ = self.cross(stack, stack, stack)
            ctx = ctx.squeeze(0)
            off = 0
            for m in aligned:
                L = aligned[m].shape[0]
                aligned[m] = aligned[m] + ctx[off:off + L]
                off += L

        tokens = {m: _pool_to_tokens(v, self.fusion_tokens)
                  for m, v in aligned.items()}
        return FusedModalities(aligned=aligned, tokens=tokens,
                               common_dim=self.common_dim,
                               target_len=self.target_len)


def _pool_to_tokens(feat: torch.Tensor, n_tokens: int) -> torch.Tensor:
    n = feat.shape[0]
    if n == n_tokens:
        return feat
    idx = torch.linspace(0, n - 1, steps=n_tokens).round().long()
    return feat[idx]

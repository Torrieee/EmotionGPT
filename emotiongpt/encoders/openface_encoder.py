"""OpenFace facial-keypoint / Action-Unit encoder (Feature 1).

AffectGPT consumes pre-extracted OpenFace face crops; here we model the
structured OpenFace output directly: per-frame Action Units (AU intensities)
and facial landmarks. These are compact, interpretable affect cues, which also
feed the evidence-attribution stage (Feature 2).

Input: tensor ``[T, F]`` (T frames, F = AU + landmark features) or an OpenFace
``.csv`` path (the standard ``AU**_r`` / ``x_*``/``y_*`` columns).
Output: ``[T_tokens, hidden]``.
"""

import torch
import torch.nn as nn

from ..registry import registry
from .base import ModalityEncoder

# Standard OpenFace 17 AU intensity columns (used for evidence labelling).
AU_NAMES = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r",
    "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU23_r",
    "AU25_r", "AU26_r", "AU45_r",
]


@registry.register_face_encoder("OpenFace")
class OpenFaceEncoder(ModalityEncoder):
    modality = "face"

    def __init__(self, hidden_size=768, in_dim=51, n_tokens=8, **_):
        super().__init__(hidden_size=hidden_size, backend="fallback")
        self.in_dim = in_dim
        self.n_tokens = n_tokens
        gen = torch.Generator().manual_seed(2)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden_size, nhead=4,
                                           dim_feedforward=hidden_size,
                                           batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers=1)

    @torch.no_grad()
    def forward(self, raw) -> torch.Tensor:
        feats = _as_face_tensor(raw, self.in_dim)             # [T, F]
        feats = self.proj(feats).unsqueeze(0)                 # [1, T, H]
        feats = self.temporal(feats)[0]
        return _pool_to_tokens(feats, self.n_tokens)


def _as_face_tensor(raw, in_dim) -> torch.Tensor:
    if isinstance(raw, str):
        raw = _read_openface_csv(raw, in_dim)
    x = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
    x = x.float()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    f = x.shape[-1]
    if f < in_dim:
        x = torch.nn.functional.pad(x, (0, in_dim - f))
    elif f > in_dim:
        x = x[:, :in_dim]
    return x


def _read_openface_csv(path, in_dim) -> torch.Tensor:
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return torch.zeros(1, in_dim)
    cols = [c for c in rows[0].keys()
            if c.strip().startswith(("AU", "x_", "y_"))]
    out = [[float(r.get(c, 0) or 0) for c in cols] for r in rows]
    return torch.tensor(out, dtype=torch.float32)


def _pool_to_tokens(feat: torch.Tensor, n_tokens: int) -> torch.Tensor:
    n = feat.shape[0]
    if n == n_tokens:
        return feat
    idx = torch.linspace(0, n - 1, steps=n_tokens).round().long()
    return feat[idx]

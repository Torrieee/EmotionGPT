"""ViViT video encoder (Feature 1).

Replaces AffectGPT's frame-level CLIP_VIT_LARGE with a *clip-level* ViViT
(Video Vision Transformer) encoder. ViViT tokenises spatio-temporal "tubelets",
so it models motion across frames instead of encoding each frame independently
-- a better fit for dynamic facial/affective cues.

Input: video frames tensor ``[T, H, W, C]`` (uint8/float) or a path when
``use_pretrained`` and decord/transformers are available.
Output: ``[T_tokens, hidden]`` temporal token sequence.
"""

import torch
import torch.nn as nn

from ..registry import registry
from .base import ModalityEncoder


@registry.register_visual_encoder("ViViT")
class ViViTVideoEncoder(ModalityEncoder):
    modality = "video"

    def __init__(self, hidden_size=768, use_pretrained=False,
                 hf_id="google/vivit-b-16x2-kinetics400", n_tokens=8,
                 image_size=224):
        self._hf_model = None
        self._hf_proc = None
        backend = "fallback"
        if use_pretrained:
            backend = self._try_load_pretrained(hf_id)
        super().__init__(hidden_size=hidden_size, backend=backend)
        self.n_tokens = n_tokens
        self.image_size = image_size

        # Deterministic offline fallback: a tubelet (Conv3d) embedding followed
        # by a tiny temporal transformer encoder -> token sequence.
        gen = torch.Generator().manual_seed(0)
        self.tubelet = nn.Conv3d(3, hidden_size, kernel_size=(2, 16, 16),
                                 stride=(2, 16, 16))
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden_size, nhead=4,
                                           dim_feedforward=hidden_size,
                                           batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers=1)

    def _try_load_pretrained(self, hf_id):
        try:
            from transformers import VivitModel, VivitImageProcessor
            self._hf_model = VivitModel.from_pretrained(hf_id).eval()
            self._hf_proc = VivitImageProcessor.from_pretrained(hf_id)
            for p in self._hf_model.parameters():
                p.requires_grad = False
            return f"pretrained:{hf_id}"
        except Exception as exc:  # offline / not installed -> fallback
            print(f"[ViViT] pretrained load failed ({exc}); using fallback.")
            return "fallback"

    @torch.no_grad()
    def forward(self, raw) -> torch.Tensor:
        if self.backend.startswith("pretrained") and self._hf_model is not None:
            frames = _to_pretrained_frames(raw)
            inputs = self._hf_proc(list(frames), return_tensors="pt")
            out = self._hf_model(**inputs).last_hidden_state  # [1, tokens, H]
            return out[0]

        # ---- fallback path ----
        x = _as_video_tensor(raw, self.image_size)            # [T, H, W, 3]
        x = x.permute(3, 0, 1, 2).unsqueeze(0)                # [1, 3, T, H, W]
        if x.shape[2] % 2 == 1:                               # tubelet depth=2
            x = torch.cat([x, x[:, :, -1:]], dim=2)
        tub = self.tubelet(x)                                 # [1, H, t, h, w]
        tub = tub.flatten(2).transpose(1, 2)                  # [1, N, H]
        tok = self.temporal(tub)[0]                           # [N, H]
        # Pool spatial tokens per temporal index down to n_tokens steps.
        return _pool_to_tokens(tok, self.n_tokens)


def _as_video_tensor(raw, image_size) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        x = raw.float()
    else:
        x = torch.as_tensor(raw, dtype=torch.float32)
    if x.dim() == 3:                  # [T, H, W] grayscale -> add channel
        x = x.unsqueeze(-1).repeat(1, 1, 1, 3)
    if x.shape[-1] != 3 and x.shape[1] == 3:   # [T, 3, H, W] -> [T, H, W, 3]
        x = x.permute(0, 2, 3, 1)
    if x.max() > 1.5:
        x = x / 255.0
    # resize naive (nearest) to square image_size to keep deps minimal
    t = x.shape[0]
    x = x.permute(0, 3, 1, 2)
    x = torch.nn.functional.interpolate(x, size=(image_size, image_size),
                                        mode="nearest")
    return x.permute(0, 2, 3, 1)


def _to_pretrained_frames(raw):
    x = _as_video_tensor(raw, 224)
    return (x * 255).clamp(0, 255).to(torch.uint8).numpy()


def _pool_to_tokens(tok: torch.Tensor, n_tokens: int) -> torch.Tensor:
    n = tok.shape[0]
    if n == n_tokens:
        return tok
    idx = torch.linspace(0, n - 1, steps=n_tokens).round().long()
    return tok[idx]

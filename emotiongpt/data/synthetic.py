"""Deterministic synthetic multimodal samples for offline demos / training."""

import numpy as np
import torch

from ..encoders.openface_encoder import AU_NAMES
from ..pipeline import MultimodalSample


def make_sample(profile: str = "happy", seed: int = 0) -> MultimodalSample:
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, 64, 64, 3, generator=g)
    frames = base + 0.05 * torch.rand(12, 64, 64, 3, generator=g)
    video = (frames.clamp(0, 1) * 255).to(torch.uint8)

    t = torch.linspace(0, 1.5, int(16000 * 1.5))
    amp = 0.20 if profile in ("happy", "angry") else 0.04
    audio = amp * torch.sin(2 * np.pi * 180 * t) + 0.01 * torch.randn(t.numel(), generator=g)

    au = 0.1 * torch.rand(10, len(AU_NAMES), generator=g)
    spike = {
        "happy": ("AU12_r", "AU06_r"),
        "sad": ("AU01_r", "AU15_r"),
        "angry": ("AU04_r", "AU07_r"),
        "surprise": ("AU05_r", "AU26_r"),
        "disgust": ("AU09_r", "AU10_r"),
    }.get(profile, ())
    for name in spike:
        au[:, AU_NAMES.index(name)] += 2.5

    subtitle = {
        "happy": "This is great, I really love how this turned out, thank you!",
        "sad": "I don't know, I feel like I failed and it makes me sad.",
        "angry": "No. I told you not to do that. This is terrible.",
        "surprise": "Wait, what? I did not expect that at all!",
        "disgust": "Ugh, that is just bad, I can't stand it.",
    }.get(profile, "I don't have experience in this area.")

    return MultimodalSample(video=video, audio=audio, face=au, subtitle=subtitle)

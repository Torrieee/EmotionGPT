"""WavLM audio encoder (Feature 1).

Replaces AffectGPT's HuBERT/ImageBind audio path with WavLM, which is strong on
paralinguistic / speaker-state cues relevant to affect. Mirrors the real
WAVLM_LARGE encoder in AffectGPT: run the backbone, take the last few hidden
layers, and return a temporal feature sequence ``[T, H]``.

Input: 16 kHz waveform tensor ``[num_samples]`` (mono) or a .wav path when
``use_pretrained``.
"""

import torch
import torch.nn as nn

from ..registry import registry
from .base import ModalityEncoder

SAMPLE_RATE = 16000


@registry.register_acoustic_encoder("WavLM")
class WavLMAudioEncoder(ModalityEncoder):
    modality = "audio"

    def __init__(self, hidden_size=768, use_pretrained=False,
                 hf_id="microsoft/wavlm-base-plus", n_tokens=8,
                 frame_ms=25, hop_ms=20):
        self._hf_model = None
        self._hf_extractor = None
        backend = "fallback"
        if use_pretrained:
            backend = self._try_load_pretrained(hf_id)
        super().__init__(hidden_size=hidden_size, backend=backend)
        self.n_tokens = n_tokens
        self.win = int(SAMPLE_RATE * frame_ms / 1000)
        self.hop = int(SAMPLE_RATE * hop_ms / 1000)

        gen = torch.Generator().manual_seed(1)
        # fallback: frame the waveform -> linear -> temporal transformer
        self.proj = nn.Linear(self.win, hidden_size)
        with torch.no_grad():
            for p in self.proj.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden_size, nhead=4,
                                           dim_feedforward=hidden_size,
                                           batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers=1)

    def _try_load_pretrained(self, hf_id):
        try:
            from transformers import WavLMModel, AutoFeatureExtractor
            self._hf_model = WavLMModel.from_pretrained(hf_id).eval()
            self._hf_extractor = AutoFeatureExtractor.from_pretrained(hf_id)
            for p in self._hf_model.parameters():
                p.requires_grad = False
            return f"pretrained:{hf_id}"
        except Exception as exc:
            print(f"[WavLM] pretrained load failed ({exc}); using fallback.")
            return "fallback"

    @torch.no_grad()
    def forward(self, raw) -> torch.Tensor:
        wav = _as_waveform(raw)
        if self.backend.startswith("pretrained") and self._hf_model is not None:
            inputs = self._hf_extractor(wav.numpy(), sampling_rate=SAMPLE_RATE,
                                        return_tensors="pt")
            hs = self._hf_model(**inputs, output_hidden_states=True).hidden_states
            feat = torch.stack(hs[-4:]).mean(0)[0]            # [T, H]
            return _pool_to_tokens(feat, self.n_tokens)

        # ---- fallback path ----
        frames = wav.unfold(0, self.win, self.hop)            # [T, win]
        if frames.numel() == 0:
            frames = torch.zeros(1, self.win)
        feat = self.proj(frames).unsqueeze(0)                 # [1, T, H]
        feat = self.temporal(feat)[0]                         # [T, H]
        return _pool_to_tokens(feat, self.n_tokens)


def _as_waveform(raw) -> torch.Tensor:
    if isinstance(raw, str):
        try:
            import soundfile as sf
            data, _ = sf.read(raw, dtype="float32")
            raw = data if data.ndim == 1 else data.mean(1)
        except Exception:
            raw = torch.zeros(SAMPLE_RATE)
    x = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
    x = x.float().flatten()
    if x.numel() < 16000:
        x = torch.nn.functional.pad(x, (0, 16000 - x.numel()))
    return x


def _pool_to_tokens(feat: torch.Tensor, n_tokens: int) -> torch.Tensor:
    n = feat.shape[0]
    if n == n_tokens:
        return feat
    idx = torch.linspace(0, n - 1, steps=n_tokens).round().long()
    return feat[idx]

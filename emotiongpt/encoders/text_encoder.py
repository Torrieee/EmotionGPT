"""Subtitle text encoder (Feature 1).

Encodes the subtitle/transcript into a short token sequence. Uses a
sentence-transformer when ``use_pretrained``; otherwise a deterministic
hashing bag-of-words embedding so the pipeline runs offline.

Input: a string. Output: ``[T_tokens, hidden]`` (one vector per sentence,
pooled/padded to ``n_tokens``).
"""

import hashlib
import re

import torch
import torch.nn as nn

from ..registry import registry
from .base import ModalityEncoder


@registry.register_text_encoder("Subtitle")
class SubtitleTextEncoder(ModalityEncoder):
    modality = "text"

    def __init__(self, hidden_size=768, use_pretrained=False,
                 hf_id="sentence-transformers/all-MiniLM-L6-v2", n_tokens=4):
        self._hf = None
        backend = "fallback"
        if use_pretrained:
            backend = self._try_load_pretrained(hf_id)
        super().__init__(hidden_size=hidden_size, backend=backend)
        self.n_tokens = n_tokens
        self.norm = nn.LayerNorm(hidden_size)

    def _try_load_pretrained(self, hf_id):
        try:
            from sentence_transformers import SentenceTransformer
            self._hf = SentenceTransformer(hf_id)
            return f"pretrained:{hf_id}"
        except Exception as exc:
            print(f"[Subtitle] pretrained load failed ({exc}); using fallback.")
            return "fallback"

    @torch.no_grad()
    def forward(self, raw) -> torch.Tensor:
        text = raw if isinstance(raw, str) else str(raw)
        sents = [s for s in re.split(r"[.!?;\n]+", text) if s.strip()] or [text]
        if self.backend.startswith("pretrained") and self._hf is not None:
            emb = torch.tensor(self._hf.encode(sents), dtype=torch.float32)
            if emb.shape[-1] != self.hidden_size:
                emb = torch.nn.functional.pad(
                    emb, (0, max(0, self.hidden_size - emb.shape[-1])))[:, :self.hidden_size]
        else:
            emb = torch.stack([self._hash_embed(s) for s in sents])
        emb = self.norm(emb)
        return _pool_to_tokens(emb, self.n_tokens)

    def _hash_embed(self, sentence: str) -> torch.Tensor:
        vec = torch.zeros(self.hidden_size)
        for tok in re.findall(r"\w+", sentence.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.hidden_size] += 1.0
            vec[(h // 7) % self.hidden_size] += 0.5
        n = vec.norm()
        return vec / n if n > 0 else vec


def _pool_to_tokens(feat: torch.Tensor, n_tokens: int) -> torch.Tensor:
    n = feat.shape[0]
    if n == n_tokens:
        return feat
    idx = torch.linspace(0, n - 1, steps=n_tokens).round().long()
    return feat[idx]

"""Interpretable per-modality signal digests.

The fused embeddings are great for a trained LLM, but for (a) the offline rule
reasoner and (b) the evidence-attribution stage we also want short, human
readable digests of each raw modality. These digests are what get printed as
"observation" strings in the evidence chain, so they must be interpretable.
"""

import re
import struct
import wave
from pathlib import Path
from typing import Optional

import torch

from .encoders.openface_encoder import AU_NAMES, _read_openface_csv

# Minimal Action-Unit -> affect descriptor map (FACS-inspired).
AU_TO_AFFECT = {
    "AU06_r": ("happy", "cheek raiser (AU06)"),
    "AU12_r": ("happy", "lip-corner pull / smile (AU12)"),
    "AU04_r": ("angry", "brow lowerer (AU04)"),
    "AU07_r": ("angry", "lid tightener (AU07)"),
    "AU01_r": ("sad", "inner-brow raiser (AU01)"),
    "AU15_r": ("sad", "lip-corner depressor (AU15)"),
    "AU09_r": ("disgust", "nose wrinkler (AU09)"),
    "AU10_r": ("disgust", "upper-lip raiser (AU10)"),
    "AU05_r": ("surprise", "upper-lid raiser (AU05)"),
    "AU26_r": ("surprise", "jaw drop (AU26)"),
    "AU20_r": ("fear", "lip stretcher (AU20)"),
}

POS_WORDS = {"great", "happy", "love", "glad", "good", "wonderful", "thanks",
             "excited", "amazing", "nice", "enjoy", "proud"}
NEG_WORDS = {"don't", "not", "no", "never", "angry", "sad", "hate", "afraid",
             "scared", "sorry", "bad", "terrible", "worried", "fail", "cant",
             "experience"}  # 'experience' kept as a hesitation/uncertainty cue


def _load_audio(raw):
    if isinstance(raw, str) and Path(raw).exists():
        with wave.open(raw, "r") as wf:
            n = wf.getnframes()
            data = wf.readframes(n)
            sampwidth = wf.getsampwidth()
            if sampwidth == 2:
                samples = struct.unpack(f"<{n}h", data)
                return torch.tensor(samples, dtype=torch.float32) / 32768.0
    return raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)


def _load_video(raw):
    if isinstance(raw, str) and raw.endswith(".pt") and Path(raw).exists():
        return torch.load(raw, weights_only=True)
    return raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)


def _load_face(raw):
    if isinstance(raw, str) and Path(raw).exists():
        return _read_openface_csv(raw, 51)
    return raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)


def face_digest(raw_face) -> Optional[dict]:
    if raw_face is None:
        return None
    x = _load_face(raw_face)
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    x = x.float()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    means = x.mean(0)
    n_au = min(len(AU_NAMES), means.shape[0])
    au_means = {AU_NAMES[i]: float(means[i]) for i in range(n_au)}
    if not au_means:
        return None
    top_au = max(au_means, key=au_means.get)
    emotion, desc = AU_TO_AFFECT.get(top_au, ("neutral", f"{top_au} active"))
    return {"emotion": emotion, "modality": "face",
            "observation": f"strongest action unit: {desc}",
            "score": au_means[top_au]}


def audio_digest(raw_audio) -> Optional[dict]:
    if raw_audio is None:
        return None
    x = _load_audio(raw_audio)
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    x = x.float().flatten()
    if x.numel() == 0:
        return None
    rms = float(x.pow(2).mean().sqrt())
    high = rms > 0.08
    return {"emotion": "high-arousal" if high else "low-arousal",
            "modality": "audio",
            "observation": f"vocal energy RMS={rms:.3f} ({'elevated' if high else 'calm'})",
            "score": rms}


def video_digest(raw_video) -> Optional[dict]:
    if raw_video is None:
        return None
    x = _load_video(raw_video)
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    x = x.float()
    if x.dim() < 3 or x.shape[0] < 2:
        return {"emotion": "neutral", "modality": "video",
                "observation": "insufficient frames for motion estimate", "score": 0.0}
    diff = (x[1:] - x[:-1]).abs().mean().item()
    diff = diff / 255.0 if diff > 1.5 else diff
    active = diff > 0.05
    return {"emotion": "expressive" if active else "neutral",
            "modality": "video",
            "observation": f"inter-frame motion={diff:.3f} ({'dynamic' if active else 'static'})",
            "score": diff}


def text_digest(subtitle) -> Optional[dict]:
    if not subtitle:
        return None
    toks = re.findall(r"[a-z']+", str(subtitle).lower())
    pos = sum(t in POS_WORDS for t in toks)
    neg = sum(t in NEG_WORDS for t in toks)
    if pos == neg == 0:
        emotion, note = "neutral", "no strong sentiment lexicon hits"
    elif neg >= pos:
        emotion, note = "negative", f"{neg} negative/uncertainty cue(s)"
    else:
        emotion, note = "positive", f"{pos} positive cue(s)"
    return {"emotion": emotion, "modality": "text",
            "observation": f"subtitle sentiment: {note}",
            "score": float(pos - neg)}

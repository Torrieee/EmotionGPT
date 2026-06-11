"""Save/load real media files for file-path based inference demos."""

import csv
import struct
import wave
from pathlib import Path

import torch

from ..encoders.openface_encoder import AU_NAMES
from ..pipeline import MultimodalSample


def save_wav(path: str, audio: torch.Tensor, sample_rate: int = 16000):
    x = audio.float().flatten().clamp(-1, 1)
    pcm = (x * 32767).to(torch.int16).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm.tolist()))


def save_openface_csv(path: str, face: torch.Tensor):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = AU_NAMES[: face.shape[-1]]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in face.tolist():
            w.writerow(row)


def save_video_tensor(path: str, video: torch.Tensor):
    """Save frame tensor [T,H,W,C] for demo reload (no video codec dep)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(video, path)


def load_video_tensor(path: str) -> torch.Tensor:
    return torch.load(path, weights_only=True)


def save_subtitle(path: str, text: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def load_subtitle(path: str) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def build_sample_from_files(
    video_pt: str = None,
    audio_wav: str = None,
    face_csv: str = None,
    subtitle_txt: str = None,
) -> MultimodalSample:
    return MultimodalSample(
        video=load_video_tensor(video_pt) if video_pt else None,
        audio=audio_wav,
        face=face_csv,
        subtitle=load_subtitle(subtitle_txt) if subtitle_txt else None,
    )

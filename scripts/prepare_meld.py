#!/usr/bin/env python3
"""Prepare MELD manifest for EmotionGPT training.

Usage:
  python scripts/prepare_meld.py --synthetic
  python scripts/prepare_meld.py --meld-root data/meld/raw/MELD.Raw --max-per-split 100
  python scripts/prepare_meld.py --csv data/meld/annotations/train_sent_emo.csv --video-root data/meld/raw/MELD.Raw
"""

import argparse
import csv
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.data.synthetic import make_sample
from emotiongpt.data.media_io import save_sample_media, save_video_tensor, save_wav

MELD_EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
PROFILE_MAP = {
    "joy": "happy", "sadness": "sad", "anger": "angry", "fear": "fear",
    "disgust": "disgust", "surprise": "surprise", "neutral": "neutral",
}
NUM_FRAMES = 12


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_mp4(video_root: str, split: str, video_name: str) -> str:
    candidates = [
        os.path.join(video_root, split, video_name),
        os.path.join(video_root, f"{split}_splits", video_name),
        os.path.join(video_root, f"{split}_splits", "output_repeated_splits_10", video_name),
        os.path.join(video_root, split, "splits", video_name),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return ""


def _extract_frames(mp4_path: str, n_frames: int = NUM_FRAMES) -> torch.Tensor:
    try:
        import cv2
    except ImportError:
        raise ImportError("pip install opencv-python-headless for MELD video extraction")
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        total = n_frames
    indices = [int(i * max(total - 1, 1) / max(n_frames - 1, 1)) for i in range(n_frames)]
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(torch.from_numpy(frame))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {mp4_path}")
    return torch.stack(frames).to(torch.uint8)


def _extract_audio_wav(mp4_path: str, wav_path: str, sample_rate: int = 16000):
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", mp4_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1",
        wav_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _materialize_clip(mp4_path: str, clip_dir: str) -> dict:
    os.makedirs(clip_dir, exist_ok=True)
    video_pt = os.path.join(clip_dir, "video.pt")
    audio_wav = os.path.join(clip_dir, "audio.wav")
    frames = _extract_frames(mp4_path)
    save_video_tensor(video_pt, frames)
    try:
        _extract_audio_wav(mp4_path, audio_wav)
    except (FileNotFoundError, subprocess.CalledProcessError):
        audio_wav = None
    return {"video": video_pt, "audio": audio_wav}


def build_synthetic_manifest(out_dir: str, per_split: int = 20) -> dict:
    samples = []
    splits = {"train": 0, "dev": 0, "test": 0}
    for i, emo in enumerate(MELD_EMOTIONS * 3):
        split = "train" if i % 3 == 0 else ("dev" if i % 3 == 1 else "test")
        if splits[split] >= per_split:
            continue
        profile = PROFILE_MAP.get(emo, "neutral")
        sample = make_sample(profile, seed=100 + i)
        clip_dir = os.path.join(out_dir, "clips", f"{split}_{emo}_{splits[split]}")
        paths = save_sample_media(sample, clip_dir)
        samples.append({
            "sample_id": f"syn_{split}_{emo}_{splits[split]}",
            "emotion": emo,
            "subtitle": sample.subtitle,
            "video": paths.get("video"),
            "audio": paths.get("audio"),
            "face": paths.get("face"),
            "split": split,
        })
        splits[split] += 1
    return {"dataset": "meld", "synthetic": True, "samples": samples}


def build_from_meld_root(meld_root: str, out_dir: str, max_per_split: int = 0,
                         extract: bool = True) -> dict:
    ann_dir = os.path.join(os.path.dirname(out_dir), "meld", "annotations")
    if not os.path.isdir(ann_dir):
        ann_dir = os.path.join(out_dir, "annotations")
    csv_base = ann_dir if os.path.isdir(ann_dir) else meld_root
    return build_from_csv(
        os.path.join(csv_base, "train_sent_emo.csv"),
        meld_root, out_dir, max_per_split=max_per_split, extract=extract,
    )


def build_from_csv(csv_path: str, video_root: str, out_dir: str,
                   max_per_split: int = 0, extract: bool = True) -> dict:
    samples = []
    counts = {"train": 0, "dev": 0, "test": 0}
    split_files = {"train": "train_sent_emo.csv", "dev": "dev_sent_emo.csv",
                   "test": "test_sent_emo.csv"}
    base = os.path.dirname(csv_path)
    skipped = 0
    for split, fname in split_files.items():
        path = csv_path if os.path.basename(csv_path) == fname else os.path.join(base, fname)
        if not os.path.isfile(path):
            print(f"[warn] missing {path}")
            continue
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if max_per_split and counts[split] >= max_per_split:
                    break
                emo = row.get("Emotion", row.get("emotion", "neutral")).strip().lower()
                utt = row.get("Utterance", row.get("utterance", "")).strip()
                dia = row.get("Dialogue_ID", row.get("dialogue_id", "0"))
                uid = row.get("Utterance_ID", row.get("utterance_id", counts[split]))
                sample_id = f"dia{dia}_utt{uid}"
                video_name = f"dia{dia}_utt{uid}.mp4"
                mp4 = _resolve_mp4(video_root, split, video_name)
                if not mp4:
                    skipped += 1
                    continue
                entry = {
                    "sample_id": sample_id,
                    "emotion": emo,
                    "subtitle": utt,
                    "video": mp4,
                    "audio": None,
                    "face": None,
                    "split": split,
                }
                if extract:
                    clip_dir = os.path.join(out_dir, "clips", sample_id)
                    media = _materialize_clip(mp4, clip_dir)
                    entry["video"] = media["video"]
                    entry["audio"] = media.get("audio")
                    sub_path = os.path.join(clip_dir, "subtitle.txt")
                    with open(sub_path, "w", encoding="utf-8") as sf:
                        sf.write(utt)
                samples.append(entry)
                counts[split] += 1
                if counts[split] % 20 == 0:
                    print(f"  {split}: {counts[split]} clips materialized")
    print(f"Done. samples={len(samples)} skipped(no video)={skipped}")
    return {"dataset": "meld", "synthetic": False, "samples": samples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--meld-root", default=None, help="Extracted MELD.Raw directory")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--max-per-split", type=int, default=0)
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = _repo_root()
    out_dir = args.out or os.path.join(root, "data", "meld")
    os.makedirs(out_dir, exist_ok=True)

    if args.synthetic:
        manifest = build_synthetic_manifest(out_dir)
    elif args.meld_root:
        manifest = build_from_meld_root(
            args.meld_root, out_dir, max_per_split=args.max_per_split,
            extract=not args.no_extract)
    elif args.csv:
        manifest = build_from_csv(
            args.csv, args.video_root or "", out_dir,
            max_per_split=args.max_per_split, extract=not args.no_extract)
    else:
        print("Specify --synthetic, --meld-root, or --csv.")
        sys.exit(1)

    out_path = os.path.join(out_dir, "manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(manifest['samples'])} samples -> {out_path}")


if __name__ == "__main__":
    main()

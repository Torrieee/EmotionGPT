#!/usr/bin/env python3
"""Resume MELD.Raw.tar.gz download from Hugging Face (declare-lab/MELD)."""

import os
import sys

from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "meld", "raw")


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"Downloading MELD.Raw.tar.gz (~10.1 GB) -> {OUT}")
    path = hf_hub_download(
        repo_id="declare-lab/MELD",
        filename="MELD.Raw.tar.gz",
        repo_type="dataset",
        local_dir=OUT,
    )
    size_gb = os.path.getsize(path) / (1024 ** 3)
    print(f"Done: {path} ({size_gb:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

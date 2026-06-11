"""Generate real media files under examples/ from synthetic profiles.

    conda run -n emotiongpt python scripts/prepare_examples.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.data.synthetic import make_sample
from emotiongpt.data.media_io import (
    save_wav, save_openface_csv, save_video_tensor, save_subtitle,
)
from emotiongpt.config import load_config, default_config_path
from emotiongpt.pipeline import EmotionReasoningPipeline


def prepare(profile: str = "happy"):
    root = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", profile)
    os.makedirs(root, exist_ok=True)
    s = make_sample(profile, seed=42)

    save_wav(os.path.join(root, "audio.wav"), s.audio)
    save_openface_csv(os.path.join(root, "openface.csv"), s.face)
    save_video_tensor(os.path.join(root, "video.pt"), s.video)
    save_subtitle(os.path.join(root, "subtitle.txt"), s.subtitle)

    cfg = load_config(default_config_path())
    res = EmotionReasoningPipeline(cfg).run(s)
    out = {
        "profile": profile,
        "recognition": res.rationale.recognition,
        "evidence": [e.__dict__ for e in res.rationale.evidence],
        "strategy": res.rationale.strategy,
        "audit_ok": res.audit.ok,
        "audit_coverage": res.audit.coverage,
        "encoders": res.encoders,
        "backend": res.backend,
        "input_files": {
            "audio": f"examples/{profile}/audio.wav",
            "face": f"examples/{profile}/openface.csv",
            "video": f"examples/{profile}/video.pt",
            "subtitle": f"examples/{profile}/subtitle.txt",
        },
    }
    json_path = os.path.join(root, "output.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Prepared {root}/")
    print(f"  audit_ok={res.audit.ok}  recognition={res.rationale.recognition}")
    return json_path


if __name__ == "__main__":
    for p in ["happy", "angry", "sad"]:
        prepare(p)

"""Run pipeline on real media files under examples/<profile>/.

First prepare files:
    conda run -n emotiongpt python scripts/prepare_examples.py

Then:
    python demo/run_real_sample.py --profile happy
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.pipeline import EmotionReasoningPipeline
from emotiongpt.data.media_io import build_sample_from_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="happy")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    root = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "examples", args.profile)
    if not os.path.isdir(root):
        print(f"Missing {root}. Run: python scripts/prepare_examples.py")
        sys.exit(1)

    sample = build_sample_from_files(
        video_pt=os.path.join(root, "video.pt"),
        audio_wav=os.path.join(root, "audio.wav"),
        face_csv=os.path.join(root, "openface.csv"),
        subtitle_txt=os.path.join(root, "subtitle.txt"),
    )

    cfg = load_config(args.config or default_config_path())
    res = EmotionReasoningPipeline(cfg).run(sample)

    print(f"== Real sample: {args.profile} ==")
    print(f"Inputs: wav + csv + video.pt + subtitle.txt")
    print(f"Encoders: {res.encoders}")
    print(res.rationale.render())
    print(res.audit.render())

    out = {
        "profile": args.profile,
        "input_type": "real_files",
        "recognition": res.rationale.recognition,
        "evidence": [e.__dict__ for e in res.rationale.evidence],
        "strategy": res.rationale.strategy,
        "audit_ok": res.audit.ok,
        "audit_coverage": res.audit.coverage,
        "encoders": res.encoders,
        "backend": res.backend,
    }
    out_path = os.path.join(root, "output_real.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

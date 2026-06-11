"""Demo: run the full multimodal emotion-reasoning pipeline (Features 1 + 2).

    python demo/run_pipeline.py
    python demo/run_pipeline.py --profile angry

Offline by default (rule reasoner + fallback encoders). To use real backbones,
set ``use_pretrained: true`` in configs/default.yaml and install transformers.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.pipeline import EmotionReasoningPipeline
from demo.synthetic import make_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="happy",
                    choices=["happy", "sad", "angry", "surprise", "disgust"])
    ap.add_argument("--question",
                    default="Please recognize all possible emotional states of the character.")
    ap.add_argument("--config", default=None, help="path to yaml config")
    args = ap.parse_args()

    cfg = load_config(args.config or default_config_path())
    print("== Building pipeline ==")
    pipe = EmotionReasoningPipeline(cfg)

    sample = make_sample(args.profile)
    result = pipe.run(sample, user_message=args.question)

    print(f"\n== Encoders (modality -> backend) ==\n{result.encoders}")
    print(f"\n== Fused LLM-ready tokens (modality -> shape) ==\n{result.fused_shapes}")
    print(f"\n== Prompt fed to {result.backend} ==\n{result.prompt}")
    print(f"\n== Structured rationale ==\n{result.rationale.render()}")
    print(f"\n== Audit ==\n{result.audit.render()}")


if __name__ == "__main__":
    main()

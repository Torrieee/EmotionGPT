"""Entry point: train fusion adapter (+ optional LoRA).

    python -m emotiongpt.training.train_adapter
    python -m emotiongpt.training.train_adapter --config configs/default.yaml
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.training.trainer import AdapterTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config or default_config_path())

    print("== EmotionGPT Adapter Training ==")
    print(f"  epochs={cfg['training']['epochs']}  lr={cfg['training']['learning_rate']}")
    print(f"  use_pretrained={cfg['model']['use_pretrained']}")

    trainer = AdapterTrainer(cfg)
    result = trainer.train()
    metrics = trainer.evaluate_audit_rate()
    result["audit_metrics"] = metrics
    print(f"\n== Post-train audit pass rate: {metrics['audit_pass_rate']:.0%} ==")

    report_path = os.path.join(cfg["training"]["output_dir"], "train_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

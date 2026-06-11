#!/usr/bin/env python3
"""Run MER-style benchmark on MELD/IEMOCAP manifest or synthetic profiles.

    python experiments/run_benchmark.py
    python experiments/run_benchmark.py --manifest data/meld/manifest.json --split test
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.eval import EvalHarness
from emotiongpt.eval.report import save_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--dataset", default="meld")
    ap.add_argument("--profiles", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config or default_config_path())
    harness = EvalHarness(cfg)

    if args.manifest or os.path.isfile(
            os.path.join(os.path.dirname(default_config_path()), "..", "data", "meld", "manifest.json")):
        manifest = args.manifest
        if manifest is None:
            manifest = os.path.normpath(
                os.path.join(os.path.dirname(default_config_path()), "..", "data", "meld", "manifest.json"))
        report = harness.run_manifest(split=args.split, dataset=args.dataset,
                                      manifest_path=manifest)
    else:
        report = harness.run(args.profiles)

    print(report.render())
    out_dir = cfg.get("eval", {}).get("output_dir", "eval_results")
    paths = save_report(report, out_dir)
    print(f"Saved: {paths}")


if __name__ == "__main__":
    main()

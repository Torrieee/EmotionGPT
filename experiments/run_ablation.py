"""Run ablation experiments and write results to experiments/ablation_results.json.

    python experiments/run_ablation.py
    python experiments/run_ablation.py --manifest data/meld/manifest.json --split test
"""

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.eval import EvalHarness


PROFILES = ["happy", "sad", "angry", "surprise", "disgust"]


def run_variant(name: str, cfg: dict, manifest: str = None, split: str = "test") -> dict:
    harness = EvalHarness(cfg)
    if manifest and os.path.isfile(manifest):
        report = harness.run_manifest(split=split, manifest_path=manifest)
    else:
        report = harness.run(PROFILES)
    return {
        "variant": name,
        "audit_pass_rate": round(report.audit_pass_rate, 4),
        "mean_evidence_coverage": round(report.mean_evidence_coverage, 4),
        "hallucination_rate": round(report.hallucination_rate, 4),
        "recognition_f1": round(report.recognition_f1, 4),
        "oov_routing_accuracy": round(report.oov_routing_accuracy, 4),
        "war": round(report.war, 4),
        "uar": round(report.uar, 4),
        "weighted_f1": round(report.weighted_f1, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    base = load_config(default_config_path())
    manifest = args.manifest
    if manifest is None:
        candidate = os.path.normpath(
            os.path.join(os.path.dirname(default_config_path()), "..", "data", "meld", "manifest.json"))
        manifest = candidate if os.path.isfile(candidate) else None

    results = []
    results.append(run_variant("baseline_linear_align", base, manifest, args.split))

    cfg_nearest = copy.deepcopy(base)
    cfg_nearest["align"]["method"] = "nearest"
    results.append(run_variant("align_nearest", cfg_nearest, manifest, args.split))

    cfg_short = copy.deepcopy(base)
    cfg_short["align"]["target_len"] = 8
    results.append(run_variant("align_len_8", cfg_short, manifest, args.split))

    cfg_fewtok = copy.deepcopy(base)
    cfg_fewtok["model"]["fusion_tokens"] = 4
    results.append(run_variant("fusion_tokens_4", cfg_fewtok, manifest, args.split))

    out_path = os.path.join(os.path.dirname(__file__), "ablation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Ablation results:")
    for r in results:
        print(f"  {r['variant']:<25}  WAR={r['war']:.0%}  UAR={r['uar']:.0%}  "
              f"F1={r['weighted_f1']:.2f}  audit={r['audit_pass_rate']:.0%}")
    print(f"\nSaved: {out_path}")
    return results


if __name__ == "__main__":
    main()

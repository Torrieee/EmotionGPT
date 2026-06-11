"""Run ablation experiments and write results to experiments/ablation_results.json.

    conda run -n emotiongpt python experiments/run_ablation.py
"""

import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.eval import EvalHarness


PROFILES = ["happy", "sad", "angry", "surprise", "disgust"]


def run_variant(name: str, cfg: dict) -> dict:
    report = EvalHarness(cfg).run(PROFILES)
    return {
        "variant": name,
        "audit_pass_rate": round(report.audit_pass_rate, 4),
        "mean_evidence_coverage": round(report.mean_evidence_coverage, 4),
        "hallucination_rate": round(report.hallucination_rate, 4),
        "recognition_f1": round(report.recognition_f1, 4),
        "oov_routing_accuracy": round(report.oov_routing_accuracy, 4),
    }


def main():
    base = load_config(default_config_path())
    results = []

    # Baseline: linear align + cross-attention fusion
    results.append(run_variant("baseline_linear_align", base))

    # Ablation: nearest-neighbor align (no linear interpolation)
    cfg_nearest = copy.deepcopy(base)
    cfg_nearest["align"]["method"] = "nearest"
    results.append(run_variant("align_nearest", cfg_nearest))

    # Ablation: shorter alignment window
    cfg_short = copy.deepcopy(base)
    cfg_short["align"]["target_len"] = 8
    results.append(run_variant("align_len_8", cfg_short))

    # Ablation: fewer fusion tokens
    cfg_fewtok = copy.deepcopy(base)
    cfg_fewtok["model"]["fusion_tokens"] = 4
    results.append(run_variant("fusion_tokens_4", cfg_fewtok))

    out_path = os.path.join(os.path.dirname(__file__), "ablation_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Ablation results:")
    for r in results:
        print(f"  {r['variant']:<25}  audit={r['audit_pass_rate']:.0%}  "
              f"F1={r['recognition_f1']:.2f}  coverage={r['mean_evidence_coverage']:.0%}")
    print(f"\nSaved: {out_path}")
    return results


if __name__ == "__main__":
    main()

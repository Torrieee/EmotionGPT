"""Run the evaluation harness and save a report.

    python demo/run_eval.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.eval import EvalHarness, LLMJudge, save_report


def main():
    cfg = load_config(default_config_path())
    harness = EvalHarness(cfg)
    report = harness.run()
    print(report.render())

    judge = LLMJudge()
    judge_scores = []
    for se in report.samples:
        from emotiongpt.pipeline import EmotionReasoningPipeline
        from emotiongpt.data.synthetic import make_sample
        pipe = EmotionReasoningPipeline(cfg)
        res = pipe.run(make_sample(se.profile))
        js = judge.score(res.rationale, res.audit,
                         list(res.encoders.keys()))
        judge_scores.append(js)
        print(f"  Judge [{se.profile}]: {js.render()}")

    paths = save_report(report, cfg.get("eval", {}).get("output_dir", "eval_results"),
                        judge_scores)
    print(f"\nReports saved:\n  {paths['json']}\n  {paths['markdown']}")


if __name__ == "__main__":
    main()

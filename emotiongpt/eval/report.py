"""Save evaluation reports as JSON + Markdown."""

import json
import os
from datetime import datetime

from .harness import EvalReport
from .llm_judge import JudgeScore


def save_report(report: EvalReport, output_dir: str = "eval_results",
                judge_scores: list = None) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = report.to_dict()
    data["timestamp"] = ts
    if judge_scores:
        data["judge_scores"] = [
            s.__dict__ if hasattr(s, "__dict__") else s for s in judge_scores
        ]

    json_path = os.path.join(output_dir, f"eval_{ts}.json")
    md_path = os.path.join(output_dir, f"eval_{ts}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    md_lines = [
        f"# EmotionGPT Evaluation Report",
        f"Generated: {ts}",
        "",
        report.render(),
    ]
    if judge_scores:
        md_lines.append("\n## LLM-as-Judge Scores")
        for js in judge_scores:
            md_lines.append(js.render() if hasattr(js, "render") else str(js))

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return {"json": json_path, "markdown": md_path}

"""Audit case study: good vs broken rationales side-by-side.

    python demo/run_case_study.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.rationale import parse_rationale, audit_rationale


CASES = {
    "good": {
        "text": """{
          "recognition": ["happy", "surprise"],
          "evidence": [
            {"emotion": "happy", "modality": "face", "observation": "smile AU12 active"},
            {"emotion": "happy", "modality": "text", "observation": "positive subtitle"},
            {"emotion": "surprise", "modality": "audio", "observation": "rising pitch"}
          ],
          "strategy": "Mirror the upbeat tone and confirm the surprise."
        }""",
        "available": ["face", "text", "audio"],
    },
    "broken_chain": {
        "text": """{
          "recognition": ["happy", "fear"],
          "evidence": [
            {"emotion": "happy", "modality": "face", "observation": "smile AU12"}
          ],
          "strategy": ""
        }""",
        "available": ["face", "text", "audio"],
    },
    "hallucinated_modality": {
        "text": """{
          "recognition": ["angry"],
          "evidence": [
            {"emotion": "angry", "modality": "smell", "observation": "made up cue"}
          ],
          "strategy": "Stay calm."
        }""",
        "available": ["face", "audio"],
    },
}


def main():
    results = {}
    for name, case in CASES.items():
        r = parse_rationale(case["text"])
        audit = audit_rationale(r, case["available"])
        print(f"\n{'='*50}")
        print(f"CASE: {name}")
        print(r.render())
        print(audit.render())
        results[name] = {
            "recognition": r.recognition,
            "audit_ok": audit.ok,
            "issues": audit.issues,
            "coverage": audit.coverage,
        }

    out = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                       "examples", "audit_case_study.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

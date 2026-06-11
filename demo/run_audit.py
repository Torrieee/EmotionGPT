"""Demo: the auditor catching a broken / hallucinated rationale (Feature 2).

    python demo/run_audit.py

Shows that the 3-stage structure makes errors *localisable*: an unsupported
emotion, a hallucinated modality, and a dangling evidence item are all flagged.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.rationale import parse_rationale, audit_rationale

GOOD = """{
  "recognition": ["happy", "surprise"],
  "evidence": [
    {"emotion": "happy", "modality": "face", "observation": "smile (AU12) active"},
    {"emotion": "happy", "modality": "text", "observation": "positive subtitle"},
    {"emotion": "surprise", "modality": "audio", "observation": "rising pitch"}
  ],
  "strategy": "Mirror the upbeat tone and confirm the surprise."
}"""

BAD = """{
  "recognition": ["happy", "fear"],
  "evidence": [
    {"emotion": "happy", "modality": "face", "observation": "smile (AU12)"},
    {"emotion": "anger", "modality": "smell", "observation": "made up"}
  ],
  "strategy": ""
}"""


def show(title, text, available):
    print(f"\n===== {title} =====")
    r = parse_rationale(text)
    print(r.render())
    print(audit_rationale(r, available).render())


if __name__ == "__main__":
    show("Well-formed rationale", GOOD, ["face", "text", "audio"])
    show("Broken rationale (should FAIL)", BAD, ["face", "text", "audio"])

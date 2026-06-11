"""Demo: open-vocabulary / long-tail emotion space.

    python demo/run_longtail.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.longtail import OVEmotionSpace


def _resolve_csv(cfg):
    csv_path = cfg.get("longtail", {}).get("emotion_wheel_csv", "data/emotion_vocab.csv")
    if not os.path.isabs(csv_path):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(root, csv_path)
    return csv_path


def main():
    cfg = load_config(default_config_path())
    lt = cfg.get("longtail", {})
    space = OVEmotionSpace(
        num_clusters=int(lt.get("num_clusters", 24)),
        embed_dim=int(lt.get("embed_dim", 128)),
        seed=int(lt.get("seed", 42)),
    ).build(_resolve_csv(cfg))

    print("== Prototype categories ==")
    print(space.summary())

    print("\n== Routing long-tail / OOV emotions ==")
    for w in ["bittersweet", "vindicated", "overwhelmed", "hangry",
              "schadenfreude", "wistful"]:
        exp = space.explain_assignment(w)
        print(f"  {w:<14} -> [{exp['cluster_id']:02d}] {exp['prototype']:<14} "
              f"sim={exp['similarity']:.2f}")
        print(f"    {exp['reason']}")

    print("\n== Online extension ==")
    a = space.add_word("doomscrolling-dread")
    print(f"  added -> prototype '{a.prototype}' (space now {len(space.vocab)} words)")


if __name__ == "__main__":
    main()

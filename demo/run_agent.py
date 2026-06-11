"""Demo: ReAct agent with self-repair on audit failure.

    python demo/run_agent.py
    python demo/run_agent.py --profile angry
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.agent import EmotionAgent
from emotiongpt.data.synthetic import make_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="happy",
                    choices=["happy", "sad", "angry", "surprise", "disgust"])
    args = ap.parse_args()

    cfg = load_config(default_config_path())
    agent = EmotionAgent(cfg)
    trace = agent.run(make_sample(args.profile))

    print(trace.render())
    print(f"\nFinal: success={trace.success}")


if __name__ == "__main__":
    main()

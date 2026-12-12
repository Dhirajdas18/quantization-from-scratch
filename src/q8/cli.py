"""q8 train --seed S [--epochs E] | q8 report <topic>"""

import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(prog="q8")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int)
    r = sub.add_parser("report")
    r.add_argument("topic", type=int)
    a = p.parse_args()
    if a.cmd == "train":
        from q8 import train
        _, hist = train.get(a.seed, a.epochs or train.SETTINGS["epochs"])
        print(json.dumps({"val": [round(v, 5) for v in hist["val"]],
                          "best_epoch": train.best_epoch(hist["val"])}))
    else:
        from q8 import report
        getattr(report, f"topic{a.topic}")()

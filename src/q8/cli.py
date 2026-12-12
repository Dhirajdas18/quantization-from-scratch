"""q8 train --seed S [--epochs E] | q8 report <topic> | q8 bench --out FILE |
q8 bench-apple --out FILE (macOS: Core ML and MLX)"""

import argparse
import json
import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "MKL_NUM_THREADS")


def _single_thread() -> None:
    """BLAS libraries read these once, when NumPy loads: set them before that."""
    for v in THREAD_VARS:
        os.environ[v] = "1"


def main() -> None:
    p = argparse.ArgumentParser(prog="q8")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int)
    r = sub.add_parser("report")
    r.add_argument("topic", type=int)
    b = sub.add_parser("bench")
    b.add_argument("--out", required=True)
    b.add_argument("--threads", default="1", choices=["1", "all"],
                   help='"1" (the post\'s setting) or "all" cores')
    ap = sub.add_parser("bench-apple")
    ap.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "bench-apple":
        import tempfile
        import warnings
        from pathlib import Path

        from q8 import apple, data, site_data
        warnings.simplefilter("ignore")
        s = data.splits()
        X, y = s["test"]
        with tempfile.TemporaryDirectory() as tmp:
            res = apple.run(site_data.load_shipped(), X, y, s["train"][0][:256], Path(tmp))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v["1000"]["median"] for k, v in res["timing"].items()}, indent=1))
        return
    if a.cmd == "bench":
        if a.threads == "1":
            _single_thread()
        import warnings
        from pathlib import Path

        from q8 import bench, data, site_data
        warnings.simplefilter("ignore")
        X, y = data.splits()["test"]
        threads = 1 if a.threads == "1" else (os.cpu_count() or 1)
        res = bench.run(site_data.load_shipped(), X, y, threads=threads)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v["1000"]["median"] for k, v in res["timing"].items()}, indent=1))
        return
    if a.cmd == "train":
        from q8 import train
        _, hist = train.get(a.seed, a.epochs or train.SETTINGS["epochs"])
        print(json.dumps({"val": [round(v, 5) for v in hist["val"]],
                          "best_epoch": train.best_epoch(hist["val"])}))
    else:
        from q8 import report
        getattr(report, f"topic{a.topic}")()

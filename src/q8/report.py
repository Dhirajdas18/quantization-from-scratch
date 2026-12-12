"""`q8 report <topic>`: the numbers (docs/data/t<N>.json) and charts (docs/) behind the README."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from q8 import data, quant, train

# The post's claims, kept only to print beside ours in the README.
POST = {"size_mb": [7.46, 1.87], "ms_per_1000": [34.6, 11.1], "acc": [87.87, 87.89],
        "agree": 99.71}


def _agg(values) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def _counts(net: nn.Module) -> tuple[int, int, int]:
    """(weights, biases, layers) of the Linear layers."""
    lin = [m for m in net.modules() if isinstance(m, nn.Linear)]
    return (sum(m.weight.numel() for m in lin), sum(m.bias.numel() for m in lin), len(lin))


def topic1(out: Path = Path("docs"), seeds=range(5), charts: bool = True) -> dict:
    """float32 vs the post's int8 copy: test accuracy, agreement and file size, per seed."""
    X, y = data.splits()["test"]
    rows = []
    for seed in seeds:
        net, _ = train.get(seed)
        q = quant.quantize(net)
        lf, lq = quant.predict(net, X), quant.predict(q, X)
        acc_f, acc_q = float((lf.argmax(1) == y).mean()), float((lq.argmax(1) == y).mean())
        agree = quant.agreement(lf, lq)
        w, b, layers = _counts(net)
        rows.append({
            "seed": seed, "acc_f32": acc_f, "acc_int8": acc_q, "change_pts": (acc_q - acc_f) * 100,
            "agree": agree, "n_disagree": int((lf.argmax(1) != lq.argmax(1)).sum()),
            "only_f32_right": int(((lf.argmax(1) == y) & (lq.argmax(1) != y)).sum()),
            "only_int8_right": int(((lq.argmax(1) == y) & (lf.argmax(1) != y)).sum()),
            "state_bytes_f32": quant.state_bytes(net), "state_bytes_int8": quant.state_bytes(q),
            "raw_bytes_f32": quant.raw_bytes(w, b, 32, 0),
            "raw_bytes_int8": quant.raw_bytes(w, b, 8, layers),
        })
    keys = [k for k in rows[0] if k != "seed"]
    t1 = {
        "settings": train.SETTINGS, "epochs": train.SETTINGS["epochs"], "per_seed": rows,
        "summary": {k: _agg([r[k] for r in rows]) for k in keys}, "post": POST,
        "env": {"torch": torch.__version__, "engine": quant.ENGINE, "threads": 1},
    }
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t1.json").write_text(json.dumps(t1, indent=1))
    if charts:
        from q8 import plots
        plots.topic1(out, t1)
    return t1

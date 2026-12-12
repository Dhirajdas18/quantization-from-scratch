"""`q8 report <topic>`: the numbers (docs/data/t<N>.json) and charts (docs/) behind the README."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from q8 import data, quant, train
from q8 import numpy_int8 as ni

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


def _rel_err(W: np.ndarray, per_channel: bool) -> tuple[float, float]:
    """(||W - s q|| / ||W||, share of weights rounded to 0) for one layer."""
    q, sc = ni.quantize_weights(W, per_channel)
    back = q.astype(np.float64) * (sc[:, None] if per_channel else sc[0])
    return float(np.linalg.norm(W - back) / np.linalg.norm(W)), float((q == 0).mean())


def _single(layers, X: np.ndarray) -> np.ndarray:
    """int8 logits with every picture on its own (batch 1), as the lab runs it."""
    return np.concatenate([ni.forward(layers, X[i:i + 1]) for i in range(len(X))])


def topic2(out: Path = Path("docs"), seeds=range(5), charts: bool = True) -> dict:
    """int8 by hand: equal to PyTorch? Per layer vs per row; which rounding changes answers;
    how much the batch matters."""
    X, y = data.splits()["test"]
    top = lambda z: z.argmax(1)  # noqa: E731
    rows = []
    for seed in seeds:
        net, _ = train.get(seed)
        f = quant.predict(net, X)
        fl = ni.float_layers(net)
        row = {"seed": seed}
        for scheme, pc, make in (("tensor", False, quant.quantize),
                                 ("channel", True, quant.quantize_per_channel)):
            layers = ni.from_float(net, pc)
            z = ni.forward(layers, X)
            z1 = _single(layers, X)
            errs = [_rel_err(W, pc) for W, _ in fl]
            row[scheme] = {
                "bit_equal": bool(np.array_equal(z, quant.predict(make(net), X))),
                "acc": float((top(z) == y).mean()), "agree": float((top(z) == top(f)).mean()),
                "agree_b1": float((top(z1) == top(f)).mean()),
                "weight_rel_err": [e for e, _ in errs], "zero_share": [zs for _, zs in errs],
            }
            if scheme == "tensor":
                row["batch_vs_single"] = float((top(z) == top(z1)).mean())
        row["agree_weights_only"] = float(
            (top(ni.fake_forward(fl, X, weights=True, inputs=False)) == top(f)).mean())
        row["agree_inputs_only"] = float(
            (top(ni.fake_forward(fl, X, weights=False, inputs=True)) == top(f)).mean())
        rows.append(row)
    summary = {k: _agg([r[k] for r in rows]) for k in
               ("batch_vs_single", "agree_weights_only", "agree_inputs_only")}
    for scheme in ("tensor", "channel"):
        summary[scheme] = {k: _agg([r[scheme][k] for r in rows])
                           for k in ("acc", "agree", "agree_b1")}
        summary[scheme]["weight_rel_err"] = [_agg([r[scheme]["weight_rel_err"][i] for r in rows])
                                             for i in range(3)]
        summary[scheme]["zero_share"] = [_agg([r[scheme]["zero_share"][i] for r in rows])
                                         for i in range(3)]
    t2 = {"per_seed": rows, "summary": summary, "batch": len(X),
          "env": {"torch": torch.__version__, "engine": quant.ENGINE}}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t2.json").write_text(json.dumps(t2, indent=1))
    if charts:
        from q8 import plots
        plots.topic2(out, t2)
    return t2


def topic3(out: Path = Path("docs"), charts: bool = True) -> dict:
    """Merge the two machines' benchmark files: speed-up = float32 time / variant time."""
    runs = {m: json.loads((out / "data" / f"t3_{m}.json").read_text()) for m in ("mac", "linux")}
    speedup = {m: {k: {b: r["timing"]["torch_f32"][b]["median"] / t["median"]
                       for b, t in v.items()} for k, v in r["timing"].items()}
               for m, r in runs.items()}
    t3 = {"machines": list(runs), "env": {m: r["env"] for m, r in runs.items()},
          "timing": {m: r["timing"] for m, r in runs.items()},
          "quality": {m: r["quality"] for m, r in runs.items()},
          "skipped": {m: r["skipped"] for m, r in runs.items()},
          "speedup": speedup, "post_ms": POST["ms_per_1000"]}
    (out / "data" / "t3.json").write_text(json.dumps(t3, indent=1))
    if charts:
        from q8 import plots
        plots.topic3(out, t3)
    return t3

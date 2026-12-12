"""`q8 report <topic>`: the numbers (docs/data/t<N>.json) and charts (docs/) behind the README."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from q8 import data, quant, train
from q8 import fewbits as fb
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


RUN_GROUPS = {"mac": "mac_t1", "linux": "linux_t1", "mac_all": "mac_tall",
              "linux_all": "linux_tall", "apple": "apple"}


def merge_runs(runs: list[dict]) -> dict:
    """Several independent runs of one benchmark: per variant and batch, the median of the runs'
    medians and the lowest and highest run. Answers are from the first run; agreement of every
    run is kept so a run that answered differently shows. Runs from different machines, thread
    counts or versions, or with different variants, are refused."""
    same = ("cpu", "threads", "torch", "system")
    for r in runs[1:]:
        if any(r["env"].get(k) != runs[0]["env"].get(k) for k in same):
            setups = [{k: x["env"].get(k) for k in same} for x in runs]
            raise ValueError(f"runs differ in setup: {setups}")
        if set(r["timing"]) != set(runs[0]["timing"]):
            diff = set(r["timing"]) ^ set(runs[0]["timing"])
            raise ValueError(f"runs timed different variants: {diff}")
    timing = {k: {b: {"median": float(np.median([r["timing"][k][b]["median"] for r in runs])),
                      "run_min": min(r["timing"][k][b]["median"] for r in runs),
                      "run_max": max(r["timing"][k][b]["median"] for r in runs),
                      "runs": len(runs)} for b in v} for k, v in runs[0]["timing"].items()}
    quality = {k: {**q, "agree_by_run": [r["quality"][k]["agree"] for r in runs]}
               for k, q in runs[0]["quality"].items()}
    return {"env": runs[0]["env"], "timing": timing, "quality": quality,
            "skipped": runs[0].get("skipped", {}), "rule": runs[0].get("rule")}


def topic3(out: Path = Path("docs"), charts: bool = True) -> dict:
    """Merge every benchmark group (docs/data/t3/<group>_r<n>.json, 3 runs each): speed-up =
    PyTorch float32 time of the same group / variant time."""
    groups = {}
    for name, stem in RUN_GROUPS.items():
        files = sorted((out / "data" / "t3").glob(f"{stem}_r*.json"))
        if files:
            groups[name] = merge_runs([json.loads(f.read_text()) for f in files])
    missing = [m for m in ("mac", "linux") if m not in groups]
    if missing:  # the chart and README need both machines; never overwrite t3.json without them
        raise FileNotFoundError(f"no docs/data/t3/ runs for {missing}")
    speedup = {m: {k: {b: g["timing"]["torch_f32"][b]["median"] / t["median"]
                       for b, t in v.items()} for k, v in g["timing"].items()}
               for m, g in groups.items()}
    t3 = {"machines": [m for m in ("mac", "linux") if m in groups], "groups": list(groups),
          "env": {m: g["env"] for m, g in groups.items()},
          "timing": {m: g["timing"] for m, g in groups.items()},
          "quality": {m: g["quality"] for m, g in groups.items()},
          "skipped": {m: g["skipped"] for m, g in groups.items()},
          "rule": {m: g["rule"] for m, g in groups.items()},
          "speedup": speedup, "post_ms": POST["ms_per_1000"]}
    (out / "data" / "t3.json").write_text(json.dumps(t3, indent=1))
    if charts:
        from q8 import plots
        plots.topic3(out, t3)
    return t3


BITS = (8, 6, 4, 3, 2)
SCHEMES = (("tensor", False), ("channel", True))
PCTS = (100.0, 99.99, 99.9, 99.5, 99.0, 98.0, 97.0, 95.0, 90.0)
WIDTHS = (32, 128, 512, 1024)


def pick_pct(val_acc: dict) -> float:
    """Highest validation accuracy; on a tie the larger percentile (clip less)."""
    return max(val_acc, key=lambda p: (val_acc[p], p))


def choose_clip(layers, val_xy) -> dict:
    """Clip percentile per (bits, scheme), from validation pictures only."""
    Xv, yv = val_xy
    out = {}
    for bits in BITS:
        out[str(bits)] = {}
        for scheme, pc in SCHEMES:
            acc = {p: float((fb.forward(fb.fake_layers(layers, bits, pc, p), Xv).argmax(1) == yv
                             ).mean()) for p in PCTS}
            out[str(bits)][scheme] = {"pct": pick_pct(acc), "val_acc": {str(p): a for p, a in
                                                                        acc.items()}}
    return out


def topic4(out: Path = Path("docs"), seeds=range(5), widths=WIDTHS, charts: bool = True) -> dict:
    """Weight-only rounding: accuracy and agreement against bits, scale scheme, width, clipping."""
    s = data.splits()
    X, y = s["test"]
    ref = fb.float_layers(train.get(0, width=1024)[0])
    clip = choose_clip(ref, s["val"])  # fixed here, before any test score below
    res = {}
    for w in widths:
        rows = []
        for seed in seeds:
            layers = fb.float_layers(train.get(seed, width=w)[0])
            f = fb.forward(layers, X).argmax(1)
            acc_f = float((f == y).mean())
            row = {"seed": seed, "acc_f32": acc_f, "bits": {}}
            for bits in BITS:
                row["bits"][str(bits)] = {}
                for scheme, pc in SCHEMES:
                    cells = {}
                    for kind, p in (("max", 100.0), ("clip", clip[str(bits)][scheme]["pct"])):
                        z = fb.forward(fb.fake_layers(layers, bits, pc, p), X).argmax(1)
                        acc = float((z == y).mean())
                        cells[kind] = {"acc": acc, "change_pts": (acc - acc_f) * 100,
                                       "agree": float((z == f).mean())}
                    row["bits"][str(bits)][scheme] = cells
            rows.append(row)
        summary = {"acc_f32": _agg([r["acc_f32"] for r in rows]), "bits": {
            b: {sc: {k: {m: _agg([r["bits"][b][sc][k][m] for r in rows])
                         for m in ("acc", "change_pts", "agree")}
                     for k in ("max", "clip")} for sc, _ in SCHEMES}
            for b in map(str, BITS)}}
        res[str(w)] = {"per_seed": rows, "summary": summary}
    a = [np.abs(W) for W, _ in ref]
    outliers = [{"max": float(v.max()), "p999": float(np.percentile(v, 99.9)),
                 "max_over_p999": float(v.max() / np.percentile(v, 99.9))} for v in a]
    zero = {str(b): {sc: [float((fb.fake(W, b, pc)[1] == 0).mean()) for W, _ in ref]
                     for sc, pc in SCHEMES} for b in BITS}
    t4 = {"rule": "weight-only, symmetric narrow range, round half to even; activations float32",
          "epochs_by_width": {str(k): v for k, v in train.EPOCHS_BY_WIDTH.items()},
          "pcts": list(PCTS), "clip": clip, "widths": res, "outliers": outliers,
          "zero_share": zero, "n_test": len(X), "n_val": len(s["val"][1])}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t4.json").write_text(json.dumps(t4, indent=1))
    if charts:
        from q8 import plots
        plots.topic4(out, t4)
    return t4


def rival_width(limit: int) -> int:
    """Largest H whose float32 784-H-H-10 torch.save size is at most limit bytes."""
    from q8 import models
    h = 1024
    while quant.state_bytes(models.mlp(h)) > limit:
        h -= 1
    return h


def wb_counts(width: int) -> tuple[int, int]:
    """(weights, biases) of 784-width-width-10."""
    return 784 * width + width * width + width * 10, 2 * width + 10


def curve_bytes(width: int, kind: str) -> int:
    """Raw bytes: f32; int8 = one scale per layer (3); int4 = one scale per row."""
    w, b = wb_counts(width)
    if kind == "f32":
        return quant.raw_bytes(w, b, 32, 0)
    if kind == "int8":
        return quant.raw_bytes(w, b, 8, 3)
    return quant.raw_bytes(w, b, 4, b)  # one scale per output row = one per bias


def topic5(out: Path = Path("docs"), seeds=range(5), widths=(32, 128, 393, 512, 1024),
           charts: bool = True) -> dict:
    """int8 big network against the float network of the same torch.save size, and accuracy
    against raw size for every width at float32 / int8 (PyTorch) / int4 (weights only, per row,
    clipped)."""
    X, y = data.splits()["test"]
    pct = json.loads((out / "data" / "t4.json").read_text())["clip"]["4"]["channel"]["pct"]
    acc = lambda z: float((z.argmax(1) == y).mean())  # noqa: E731
    big_bytes = quant.state_bytes(quant.quantize(train.get(0, width=1024)[0]))
    H = rival_width(big_bytes)
    per = {w: [] for w in widths}
    for w in widths:
        for seed in seeds:
            net, _ = train.get(seed, width=w)
            row = {"seed": seed, "f32": acc(quant.predict(net, X)),
                   "int8": acc(quant.predict(quant.quantize(net), X)),
                   "int4": acc(fb.forward(fb.fake_layers(fb.float_layers(net), 4, True, pct), X))}
            if w == 1024:
                row["int8_row"] = acc(quant.predict(quant.quantize_per_channel(net), X))
            per[w].append(row)
    if H not in per:
        per[H] = [{"seed": s, "f32": acc(quant.predict(train.get(s, width=H)[0], X))}
                  for s in seeds]
    big, riv = per[1024], per[H]
    duel = {"int8_big": _agg([r["int8"] for r in big]),
            "int8_big_row": _agg([r["int8_row"] for r in big]),
            "float_rival": _agg([r["f32"] for r in riv])}
    diff = duel["int8_big"]["mean"] - duel["float_rival"]["mean"]
    wins = sum(a["int8"] > b["f32"] for a, b in zip(big, riv, strict=True))
    # a winner only when every seed of one beats every seed of the other; else the ranges overlap
    int8_clear = min(r["int8"] for r in big) > max(r["f32"] for r in riv)
    float_clear = max(r["int8"] for r in big) < min(r["f32"] for r in riv)
    t5 = {"int4_pct": pct, "rival": {
        "width": H, "bytes_int8_big": big_bytes,
        "bytes_float_rival": quant.state_bytes(train.get(0, width=H)[0]),
        "summary": duel, "diff_pts": 100 * diff, "int8_wins_of": [int(wins), len(big)],
        "winner": "int8_big" if int8_clear else "float_rival" if float_clear else "tie"},
        "curve": {str(w): {k: {"bytes": curve_bytes(w, k), "acc": _agg([r[k] for r in per[w]])}
                           for k in ("f32", "int8", "int4")} for w in widths},
        "per_seed": {str(w): v for w, v in per.items()},
        "epochs_by_width": {str(k): v for k, v in train.EPOCHS_BY_WIDTH.items()}}
    (out / "data" / "t5.json").write_text(json.dumps(t5, indent=1))
    if charts:
        from q8 import plots
        plots.topic5(out, t5)
    return t5

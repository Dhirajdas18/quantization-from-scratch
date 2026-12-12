"""README charts in the series style: paired accuracy dots and grids of pictures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e6e5e1"
# Categorical slots in fixed order (validated: CVD + normal-vision separation pass).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED = "#a3a29c"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT_2,
            "font.size": 10,
            "figure.dpi": 110,
        }
    )

from q8 import data, quant, train  # noqa: E402

F32, INT8 = SERIES[0], SERIES[1]


def pairs(ax, rows: list[dict]) -> None:
    """Per seed: float32 and int8 test accuracy as two dots joined by a thin line."""
    for i, r in enumerate(rows):
        a, b = 100 * r["acc_f32"], 100 * r["acc_int8"]
        ax.plot([i, i], [a, b], color=MUTED, lw=1, zorder=1)
        ax.scatter([i], [a], s=60, color=F32, edgecolor=SURFACE, lw=2, zorder=2,
                   label="float32" if i == 0 else None)
        ax.scatter([i], [b], s=60, color=INT8, edgecolor=SURFACE, lw=2, zorder=3,
                   label="int8" if i == 0 else None)
    ax.set_xticks(range(len(rows)), [f"seed {r['seed']}" for r in rows])
    ax.set_ylabel("test accuracy (%)")
    ax.legend(loc="lower right")


def disagreements(out: Path, seed: int) -> None:
    """Every test picture where the seed's float32 and int8 nets pick different classes."""
    X, y = data.splits()["test"]
    net, _ = train.get(seed)
    lf, lq = quant.predict(net, X), quant.predict(quant.quantize(net), X)
    idx = np.flatnonzero(lf.argmax(1) != lq.argmax(1))
    cols = 9
    nrows = max(1, -(-len(idx) // cols))  # one empty row when the copies never disagree
    style()
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 1.35, nrows * 1.75 + 0.5))
    for ax in np.ravel(axes):
        ax.set_axis_off()
    for ax, i in zip(np.ravel(axes), idx, strict=False):
        ax.imshow(1 - X[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"true {data.CLASSES[y[i]]}\nf32 {data.CLASSES[lf[i].argmax()]}\n"
                     f"int8 {data.CLASSES[lq[i].argmax()]}", fontsize=7, color=TEXT_2,
                     loc="center", fontweight="normal")
    fig.suptitle(f"The {len(idx)} of 10,000 test pictures where the two copies disagree "
                 f"(seed {seed})",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "t1_disagree.png", dpi=110)
    plt.close(fig)


def topic1(out: Path, t1: dict) -> None:
    style()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    pairs(ax, t1["per_seed"])
    ax.set_title("int8 keeps the accuracy: same net, two copies, 5 seeds")
    fig.tight_layout()
    fig.savefig(out / "t1_pairs.png", dpi=110)
    plt.close(fig)
    disagreements(out, t1["per_seed"][0]["seed"])


def topic2(out: Path, t2: dict) -> None:
    """Changed answers out of 10,000 per seed, for each rounding switched on alone and together."""
    rows = t2["per_seed"]
    n = t2["batch"]
    cases = [("weights only", lambda r: r["agree_weights_only"]),
             ("inputs only", lambda r: r["agree_inputs_only"]),
             ("both, one scale per layer", lambda r: r["tensor"]["agree"]),
             ("both, one scale per row", lambda r: r["channel"]["agree"])]
    style()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (_, get) in enumerate(cases):
        vals = [round((1 - get(r)) * n) for r in rows]
        ys = [k + 0.08 * (j - 2) for j in range(len(vals))]  # equal values stay visible
        ax.scatter(vals, ys, s=60, color=SERIES[0], edgecolor=SURFACE, lw=2,
                   zorder=2)
        ax.plot([np.mean(vals)] * 2, [k - 0.3, k + 0.3], color=TEXT, lw=2, zorder=3)
    ax.set_yticks(range(len(cases)), [c for c, _ in cases])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel(f"test pictures (of {n:,}) whose answer differs from the float network")
    ax.grid(axis="y", visible=False)
    ax.set_title("Which rounding changes answers (5 seeds, bar = mean)")
    fig.tight_layout()
    fig.savefig(out / "t2_split.png", dpi=110)
    plt.close(fig)


NAMES = {"torch_f32": "PyTorch float32", "torch_ao_int8[qnnpack]": "PyTorch int8, qnnpack",
         "torch_ao_int8[x86]": "PyTorch int8, x86", "torch_ao_int8[fbgemm]": "PyTorch int8, fbgemm",
         "torch_ao_int8[onednn]": "PyTorch int8, oneDNN", "torchao_w8a8": "torchao int8",
         "torchao_w8": "torchao int8 weights only", "numpy_f32": "NumPy float32",
         "numpy_int8": "NumPy int8 (by hand)"}


def topic3(out: Path, t3: dict) -> None:
    """One panel per machine: ms per 1,000 pictures (log scale), one row per path, one dot per
    batch size."""
    order = [k for k in NAMES if any(k in t3["timing"][m] for m in t3["machines"])]
    batches = [("1", "1 picture at a time"), ("64", "batches of 64"), ("1000", "batches of 1,000")]
    style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, sharex=True)
    titles = {"mac": f"This Mac ({t3['env']['mac']['cpu']})",
              "linux": f"Linux runner ({t3['env']['linux']['cpu']})"}
    for ax, m in zip(axes, t3["machines"], strict=True):
        for row, k in enumerate(order):
            if k not in t3["timing"][m]:
                ax.text(0.02, row, "not available on this machine", va="center", fontsize=8,
                        color=TEXT_2, transform=ax.get_yaxis_transform())
                continue
            for j, (b, label) in enumerate(batches):
                ax.scatter(t3["timing"][m][k][b]["median"], row + (j - 1) * 0.18, s=40,
                           color=SERIES[j], edgecolor=SURFACE, lw=1.5, zorder=2,
                           label=label if row == 0 else None)
        ax.set_xscale("log")
        ax.set_title(titles[m], fontsize=11)
        ax.set_xlabel("ms per 1,000 pictures, one CPU thread (log scale)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [NAMES[k] for k in order])
    axes[0].invert_yaxis()
    fig.suptitle("Time per 1,000 pictures: lower is faster", x=0.01, ha="left", fontsize=13,
                 fontweight="semibold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=9,
               bbox_to_anchor=(0.99, 0.99))
    fig.savefig(out / "t3_speed.png", dpi=110)
    plt.close(fig)


SCHEME_NAMES = {"tensor": "one scale per layer", "channel": "one scale per row"}


def _bits_axis(ax, bits: list[str]) -> None:
    ax.set_xticks(range(len(bits)), [f"{b} bits" for b in bits])
    ax.set_xlabel("bits per weight (weights only; the maths stays float)")


def topic4(out: Path, t4: dict) -> None:
    """t4_bits: the 1024 net, accuracy against bits for both scale schemes, with and without
    clipping. t4_widths: change in accuracy against bits, one line per width, clipped scale (with
    max |w| the outliers hide the width effect)."""
    bits = list(t4["clip"])
    s = t4["widths"]["1024"]["summary"]
    style()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    f = s["acc_f32"]["mean"] * 100
    ax.axhline(f, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(len(bits) - 1, f + 0.6, f"float32 {f:.1f}%", ha="right", va="bottom", color=TEXT_2,
            fontsize=9)
    for j, (sc, color) in enumerate((("tensor", SERIES[0]), ("channel", SERIES[1]))):
        for kind, ls in (("max", "-"), ("clip", (0, (2, 2)))):
            g = [s["bits"][b][sc][kind]["acc"] for b in bits]
            xs = np.arange(len(bits)) + (j * 2 + (kind == "clip") - 1.5) * 0.06
            m = [100 * v["mean"] for v in g]
            err = [[100 * (v["mean"] - v["min"]) for v in g], [100 * (v["max"] - v["mean"])
                                                                for v in g]]
            label = SCHEME_NAMES[sc] + (", scale from max |w|" if kind == "max"
                                        else ", clipped scale")
            ax.errorbar(xs, m, yerr=err, color=color, ls=ls, marker="o", ms=5, capsize=0,
                        elinewidth=1.2, label=label, zorder=2)
    _bits_axis(ax, bits)
    ax.set_ylabel("test accuracy (%), mean of 5 seeds, bar = min to max")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("Rounding the 1024-wide network's weights to fewer bits")
    fig.tight_layout()
    fig.savefig(out / "t4_bits.png", dpi=110)
    plt.close(fig)

    widths = list(t4["widths"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, sc in zip(axes, ("tensor", "channel"), strict=True):
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        for k, w in enumerate(widths):
            g = [t4["widths"][w]["summary"]["bits"][b][sc]["clip"]["change_pts"] for b in bits]
            ax.plot(range(len(bits)), [v["mean"] for v in g], marker="o", ms=5,
                    color=SERIES[k], label=f"784-{w}-{w}-10", zorder=2)
            ax.fill_between(range(len(bits)), [v["min"] for v in g], [v["max"] for v in g],
                            color=SERIES[k], alpha=0.12, lw=0, zorder=1)
        _bits_axis(ax, bits)
        ax.set_title(f"{SCHEME_NAMES[sc].capitalize()}, clipped scale", fontsize=11)
    axes[0].set_ylabel("change in test accuracy (points), 5 seeds")
    axes[0].legend(loc="lower left", fontsize=9, title="network", title_fontsize=9)
    fig.suptitle("Which networks break first", x=0.01, ha="left", fontsize=13,
                 fontweight="semibold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "t4_widths.png", dpi=110)
    plt.close(fig)


def topic5(out: Path, t5: dict) -> None:
    """Test accuracy against raw bytes (log), one line per storage format across widths."""
    kinds = [("f32", "float32", SERIES[0]),
             ("int8", "int8 (PyTorch, weights and inputs)", SERIES[1]),
             ("int4", "int4 (weights only, per row, clipped)", SERIES[2])]
    widths = sorted(t5["curve"], key=int)
    style()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for k, label, color in kinds:
        pts = [t5["curve"][w][k] for w in widths]
        xs = [p["bytes"] for p in pts]
        m = [100 * p["acc"]["mean"] for p in pts]
        err = [[100 * (p["acc"]["mean"] - p["acc"]["min"]) for p in pts],
               [100 * (p["acc"]["max"] - p["acc"]["mean"]) for p in pts]]
        ax.errorbar(xs, m, yerr=err, color=color, marker="o", ms=5, capsize=0, elinewidth=1.2,
                    label=label, zorder=2)
    for w in widths:
        p = t5["curve"][w]["f32"]
        ax.annotate(f"{w} wide", (p["bytes"], 100 * p["acc"]["mean"]), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=8, color=TEXT_2)
    ax.set_xscale("log")
    ax.set_xlabel("raw size: packed weights + float32 biases and scales (bytes, log scale)")
    ax.set_ylabel("test accuracy (%), 5 seeds, bar = min to max")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Accuracy against size: higher and further left is better")
    fig.tight_layout()
    fig.savefig(out / "t5_curve.png", dpi=110)
    plt.close(fig)

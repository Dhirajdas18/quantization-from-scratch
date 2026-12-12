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

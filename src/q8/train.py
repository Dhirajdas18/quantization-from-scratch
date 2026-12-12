"""Mini-batch training on CPU with Adam, the fixed epoch rule, and a weight cache in runs/."""

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from q8 import data, models

# epochs: fixed once by best_epoch on seed 0's validation loss over 30 epochs (see README).
SETTINGS = {"epochs": 8, "batch": 128, "lr": 1e-3, "split": data.SPLIT,
            "loss": "cross-entropy mean", "net": "784-1024-1024-10 relu"}
# Same rule per width (seed 0, 30 epochs, validation loss), fixed before any test number; 32 was
# still improving at the 30-epoch cap.
# 393 = topic 5 rival: the widest float net no bigger on disk than the int8 1024 net.
EPOCHS_BY_WIDTH = {32: 30, 128: 15, 393: 13, 512: 9, 1024: SETTINGS["epochs"]}
RUNS = Path(os.environ.get("Q8_RUNS", "runs"))
THREADS = 4


def best_epoch(val: list[float]) -> int:
    """1-based epoch with the lowest validation loss; the first one on ties."""
    return min(range(len(val)), key=lambda i: val[i]) + 1


def cache_key(**settings) -> str:
    blob = json.dumps(settings, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def run_key(epochs: int, width: int = 1024) -> str:
    """width joins the key only when it is not the post's 1024."""
    extra = {} if width == 1024 else {"width": width}
    return cache_key(**{**SETTINGS, "epochs": epochs}, **extra)


def fit(model: torch.nn.Module, train_xy: tuple, val_xy: tuple, seed: int, epochs: int,
        batch: int, lr: float) -> dict[str, list[float]]:
    """Adam on shuffled mini-batches (torch.Generator(seed + 1000)). Returns per-epoch mean train
    loss, validation loss and validation accuracy."""
    X, y = (torch.from_numpy(a) for a in train_xy)
    Xv, yv = (torch.from_numpy(a) for a in val_xy)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 1000)
    hist = {"train": [], "val": [], "val_acc": []}
    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(X), generator=gen).split(batch):
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        hist["train"].append(total / len(X))
        model.eval()
        with torch.no_grad():
            out = model(Xv)
            hist["val"].append(F.cross_entropy(out, yv).item())
            hist["val_acc"].append((out.argmax(1) == yv).float().mean().item())
    return hist


def train(seed: int, epochs: int, width: int = 1024) -> tuple[torch.nn.Module, dict]:
    s = data.splits()
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    model = models.mlp(width)
    hist = fit(model, s["train"], s["val"], seed, epochs, SETTINGS["batch"], SETTINGS["lr"])
    return model.eval(), hist


def save(path: Path, model: torch.nn.Module, hist: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    torch.save({"state": model.state_dict(), "history": hist}, tmp)
    tmp.replace(path)  # a half-written file never looks like a finished run


def get(seed: int, epochs: int | None = None, width: int = 1024
        ) -> tuple[torch.nn.Module, dict]:
    """Cached net; epochs default to the fixed count for the width."""
    epochs = epochs or EPOCHS_BY_WIDTH[width]
    path = RUNS / f"mlp-s{seed}-{run_key(epochs, width)}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        model = models.mlp(width)
        model.load_state_dict(saved["state"])
        return model.eval(), saved["history"]
    model, hist = train(seed, epochs, width)
    save(path, model, hist)
    return model, hist

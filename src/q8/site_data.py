"""Files for the live lab: seed 0's float32 weights as a raw .bin, 24 test pictures, and the first
1,000 test pictures (uint8) the "fewer bits" panel scores. The lab
computes both the float and the 8-bit answers itself (site/mlp.js, site/int8.js), one picture at a
time; the "they disagree" marks are computed the same way, per weight-scale scheme."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from q8 import data, models, quant, train
from q8 import numpy_int8 as ni

SITE = Path(__file__).resolve().parents[2] / "site"


def weights_bin(net: nn.Module) -> tuple[bytes, dict]:
    """Little-endian float32, layer order W1, b1, W2, b2, W3, b3, PyTorch (out, in) layout."""
    arrays = [p.detach().numpy().astype("<f4") for m in net if isinstance(m, nn.Linear)
              for p in (m.weight, m.bias)]
    blob = b"".join(a.tobytes() for a in arrays)
    return blob, {"shapes": [list(a.shape) for a in arrays],
                  "sha256": hashlib.sha256(blob).hexdigest()}


def load_shipped() -> nn.Module:
    """The lab's seed-0 network from site/weights, the same on every machine."""
    meta = json.loads((SITE / "weights" / "mlp-s0.json").read_text())
    flat = np.frombuffer((SITE / "weights" / "mlp-s0.bin").read_bytes(), "<f4")
    net, at = models.mlp(), 0
    with torch.no_grad():
        for p, shape in zip(net.parameters(), meta["shapes"], strict=True):
            n = int(np.prod(shape))
            p.copy_(torch.from_numpy(flat[at:at + n].reshape(shape).copy()))
            at += n
    return net.eval()


def grid_indices(y: np.ndarray, disagree: np.ndarray) -> list[int]:
    """The first 2 pictures of each class (not among the shown disagreements), then up to 4
    chosen disagreements."""
    shown = list(disagree[:4])
    per_class: list[int] = []
    for c in range(10):
        per_class += [int(i) for i in np.flatnonzero(y == c) if i not in shown][:2]
    return per_class + [int(i) for i in shown]


def _float_top(net: nn.Module, X: np.ndarray) -> np.ndarray:
    h = X
    layers = ni.float_layers(net)
    for i, (W, b) in enumerate(layers):
        h = h @ W.T + b
        h = np.maximum(h, 0) if i < len(layers) - 1 else h
    return h.argmax(1)


def _int8_top_single(net: nn.Module, X: np.ndarray, per_channel: bool) -> np.ndarray:
    """8-bit answers one picture at a time, as the lab computes them."""
    layers = ni.from_float(net, per_channel)
    return np.array([ni.forward(layers, X[i:i + 1])[0].argmax() for i in range(len(X))])


def build(out: Path = Path("site")) -> None:
    X, y = data.splits()["test"]
    net, _ = train.get(0)
    f = _float_top(net, X)
    differ = {s: _int8_top_single(net, X, pc) != f for s, pc in (("tensor", False),
                                                                 ("channel", True))}
    shown = list(np.flatnonzero(differ["tensor"])[:2])
    shown += [int(i) for i in np.flatnonzero(differ["channel"]) if i not in shown][:2]
    idx = grid_indices(y, np.array(shown))
    raw = np.round(X[idx] * 255).astype(np.uint8)
    items = [{"index": i, "label": int(y[i]), "b64": base64.b64encode(raw[k].tobytes()).decode(),
              "disagree": {s: bool(d[i]) for s, d in differ.items()}}
             for k, i in enumerate(idx)]
    blob, meta = weights_bin(net)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "weights" / "mlp-s0.bin").write_bytes(blob)
    (out / "weights" / "mlp-s0.json").write_text(json.dumps(meta))
    (out / "data" / "test1k.bin").write_bytes(np.round(X[:1000] * 255).astype(np.uint8).tobytes())
    (out / "data" / "test1k.json").write_text(json.dumps({"labels": y[:1000].tolist()}))
    sizes = {"f32": quant.state_bytes(net), "int8": quant.state_bytes(quant.quantize(net))}
    grid = {"classes": list(data.CLASSES), "items": items, "sizes": sizes}
    (out / "data" / "grid.json").write_text(json.dumps(grid))


if __name__ == "__main__":
    build()

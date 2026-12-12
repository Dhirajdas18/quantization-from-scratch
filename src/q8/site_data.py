"""Files for the live lab: seed 0's float32 weights as a raw .bin, and 24 test pictures with the
PyTorch int8 copy's top three answers (precomputed; the lab computes the float answers itself)."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from q8 import data, quant, train


def weights_bin(net: nn.Module) -> tuple[bytes, dict]:
    """Little-endian float32, layer order W1, b1, W2, b2, W3, b3, PyTorch (out, in) layout."""
    arrays = [p.detach().numpy().astype("<f4") for m in net if isinstance(m, nn.Linear)
              for p in (m.weight, m.bias)]
    blob = b"".join(a.tobytes() for a in arrays)
    return blob, {"shapes": [list(a.shape) for a in arrays],
                  "sha256": hashlib.sha256(blob).hexdigest()}


def grid_indices(y: np.ndarray, disagree: np.ndarray) -> list[int]:
    """The first 2 pictures of each class (not among the shown disagreements), then the first 4
    pictures where the float and int8 copies disagree."""
    shown = list(disagree[:4])
    per_class: list[int] = []
    for c in range(10):
        per_class += [int(i) for i in np.flatnonzero(y == c) if i not in shown][:2]
    return per_class + [int(i) for i in shown]


def _top3(p: np.ndarray) -> list[dict]:
    return [{"c": int(c), "p": round(float(p[c]), 4)} for c in np.argsort(-p, kind="stable")[:3]]


def build(out: Path = Path("site")) -> None:
    X, y = data.splits()["test"]
    net, _ = train.get(0)
    q = quant.quantize(net)
    lf, lq = quant.predict(net, X), quant.predict(q, X)
    idx = grid_indices(y, np.flatnonzero(lf.argmax(1) != lq.argmax(1)))
    pq = torch.softmax(torch.from_numpy(lq[idx]), 1).numpy()
    raw = np.round(X[idx] * 255).astype(np.uint8)
    items = [{"index": i, "label": int(y[i]), "b64": base64.b64encode(raw[k].tobytes()).decode(),
              "int8_top3": _top3(pq[k]), "disagree": bool(lf[i].argmax() != lq[i].argmax())}
             for k, i in enumerate(idx)]
    blob, meta = weights_bin(net)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "weights" / "mlp-s0.bin").write_bytes(blob)
    (out / "weights" / "mlp-s0.json").write_text(json.dumps(meta))
    grid = {"classes": list(data.CLASSES), "items": items,
            "sizes": {"f32": quant.state_bytes(net), "int8": quant.state_bytes(q)}}
    (out / "data" / "grid.json").write_text(json.dumps(grid))


if __name__ == "__main__":
    build()

"""site/int8.js must give the NumPy rebuild's 8-bit values and logits exactly, one picture at a
time."""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from q8 import numpy_int8 as ni

SITE = Path(__file__).parents[1] / "site"
INT8_JS = json.dumps((SITE / "int8.js").as_uri())
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _shipped_layers():
    meta = json.loads((SITE / "weights" / "mlp-s0.json").read_text())
    flat = np.frombuffer((SITE / "weights" / "mlp-s0.bin").read_bytes(), "<f4")
    arrays, at = [], 0
    for shape in meta["shapes"]:
        n = int(np.prod(shape))
        arrays.append(flat[at:at + n].reshape(shape))
        at += n
    return arrays[0::2], arrays[1::2]


def _grid_pixels():
    grid = json.loads((SITE / "data" / "grid.json").read_text())
    return np.stack([np.frombuffer(base64.b64decode(it["b64"]), np.uint8) for it in grid["items"]])


def _node(script: str) -> str:
    res = subprocess.run(["node", "--input-type=module", "-"], input=script, capture_output=True,
                         text=True)
    assert res.returncode == 0, res.stderr
    return res.stdout


@needs_node
@pytest.mark.parametrize("per_channel", [False, True])
def test_int8js_bit_equal(per_channel):
    Ws, bs = _shipped_layers()
    raw = _grid_pixels()
    out = _node(f"""
import {{ readFileSync }} from "node:fs";
import {{ loadWeights }} from {json.dumps((SITE / "mlp.js").as_uri())};
import {{ quantizeLayers, forwardInt8, pixelsToInput }} from {INT8_JS};
const meta = JSON.parse(readFileSync({json.dumps(str(SITE / "weights" / "mlp-s0.json"))}, "utf8"));
const buf = readFileSync({json.dumps(str(SITE / "weights" / "mlp-s0.bin"))});
const L = loadWeights(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length), meta);
const Q = quantizeLayers(L, {json.dumps(per_channel)});
const X = {json.dumps(raw.tolist())};
console.log(JSON.stringify({{
  q: Q.map((l) => Array.from(l.q.subarray(0, 4096))),
  s: Q.map((l) => Array.from(l.s)),
  z: X.map((x) => Array.from(forwardInt8(Q, pixelsToInput(Uint8Array.from(x))))),
}}));
""")
    js = json.loads(out)
    layers = [(*ni.quantize_weights(W, per_channel), b) for W, b in zip(Ws, bs, strict=True)]
    for (q, s, _), jq, jsc in zip(layers, js["q"], js["s"], strict=True):
        assert np.array_equal(q.ravel()[:4096], jq)
        assert np.array_equal(s, jsc)
    X = raw.astype(np.float32) / np.float32(255)
    want = np.concatenate([ni.forward(layers, X[i:i + 1]) for i in range(len(X))])
    assert np.array_equal(np.array(js["z"], np.float32), want)


@needs_node
def test_pixels_match_numpy_scaling():
    out = _node(f"""
import {{ pixelsToInput }} from {INT8_JS};
const px = Uint8Array.from({{length: 256}}, (_, i) => i);
console.log(JSON.stringify(Array.from(pixelsToInput(px))));
""")
    want = np.arange(256, dtype=np.uint8).astype(np.float32) / np.float32(255)
    assert np.array_equal(np.array(json.loads(out), np.float32), want)


@needs_node
def test_round_half_even_js():
    out = _node(f"""
import {{ roundHalfEven }} from {INT8_JS};
console.log(JSON.stringify([2.5, 3.5, -2.5, -3.5, 0.5, -0.5, 1.4999, -127.5].map(roundHalfEven)));
""")
    assert json.loads(out) == [2, 4, -2, -4, 0, 0, 1, -128]


def test_grid_flags_match_lab_arithmetic():
    """The dots mark pictures where float and 8-bit differ as the lab computes them: one picture
    at a time, per weight-scale scheme."""
    grid = json.loads((SITE / "data" / "grid.json").read_text())
    Ws, bs = _shipped_layers()
    X = _grid_pixels().astype(np.float32) / np.float32(255)
    h = X
    for i, (W, b) in enumerate(zip(Ws, bs, strict=True)):
        h = h @ W.T + b
        h = np.maximum(h, 0) if i < 2 else h
    f = h.argmax(1)
    for scheme, pc in (("tensor", False), ("channel", True)):
        layers = [(*ni.quantize_weights(W, pc), b) for W, b in zip(Ws, bs, strict=True)]
        q = np.array([ni.forward(layers, X[i:i + 1])[0].argmax() for i in range(len(X))])
        assert [it["disagree"][scheme] for it in grid["items"]] == (q != f).tolist()
        assert sum(it["disagree"][scheme] for it in grid["items"]) >= 2

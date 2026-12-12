"""site/fewbits.js must round the weights exactly as q8/fewbits.py does, and score the shipped
1,000 test pictures with the same answers."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from q8 import data
from q8 import fewbits as fb

SITE = Path(__file__).parents[1] / "site"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
PRELUDE = f"""
import {{ readFileSync }} from "node:fs";
import {{ loadWeights }} from {json.dumps((SITE / "mlp.js").as_uri())};
import {{ fakeLayers, score }} from {json.dumps((SITE / "fewbits.js").as_uri())};
const meta = JSON.parse(readFileSync({json.dumps(str(SITE / "weights" / "mlp-s0.json"))}, "utf8"));
const buf = readFileSync({json.dumps(str(SITE / "weights" / "mlp-s0.bin"))});
const L = loadWeights(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length), meta);
const raw = readFileSync({json.dumps(str(SITE / "data" / "test1k.bin"))});
const px = new Uint8Array(raw.buffer, raw.byteOffset, raw.length);
"""


def _node(script: str) -> dict:
    res = subprocess.run(["node", "--input-type=module", "-"], input=PRELUDE + script,
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _shipped():
    meta = json.loads((SITE / "weights" / "mlp-s0.json").read_text())
    flat = np.frombuffer((SITE / "weights" / "mlp-s0.bin").read_bytes(), "<f4")
    arrays, at = [], 0
    for shape in meta["shapes"]:
        n = int(np.prod(shape))
        arrays.append(flat[at:at + n].reshape(shape))
        at += n
    return list(zip(arrays[0::2], arrays[1::2], strict=True))


def test_subset_is_first_1000_test_pictures():
    X, y = data.splits()["test"]
    raw = np.frombuffer((SITE / "data" / "test1k.bin").read_bytes(), np.uint8).reshape(-1, 784)
    assert len(raw) == 1000
    assert np.array_equal(raw.astype(np.float32) / np.float32(255), X[:1000])
    meta = json.loads((SITE / "data" / "test1k.json").read_text())
    assert meta["labels"] == y[:1000].tolist()


@needs_node
@pytest.mark.parametrize("bits", [8, 6, 4, 3, 2])
@pytest.mark.parametrize("per_channel", [False, True])
def test_fake_layers_bit_equal(bits, per_channel):
    js = _node(f"""
const F = fakeLayers(L, {bits}, {json.dumps(per_channel)});
console.log(JSON.stringify(F.map((l) => ({{ w: Array.from(l.W.subarray(0, 8192)),
  s: Array.from(l.s) }}))));
""")
    for (W, _), j in zip(_shipped(), js, strict=True):
        W_hat, _, s = fb.fake(W, bits, per_channel)
        assert np.array_equal(np.array(j["w"], np.float32), W_hat.ravel()[:8192])
        assert np.array_equal(np.array(j["s"], np.float32), s)


@needs_node
@pytest.mark.parametrize("bits,per_channel", [(8, False), (4, True), (2, False), (2, True)])
def test_score_matches_numpy(bits, per_channel):
    js = _node(f"""
console.log(JSON.stringify(score(fakeLayers(L, {bits}, {json.dumps(per_channel)}), px)));
""")
    X = np.frombuffer((SITE / "data" / "test1k.bin").read_bytes(), np.uint8).reshape(-1, 784)
    z = fb.forward(fb.fake_layers(_shipped(), bits, per_channel), X.astype(np.float32) / 255)
    top = z.argmax(1)
    gap = np.sort(z, 1)[:, -1] - np.sort(z, 1)[:, -2]
    differ = np.flatnonzero(np.array(js) != top)
    assert all(gap[i] < 1e-4 for i in differ), (differ, gap[differ])  # only float near-ties
    assert len(differ) <= 1

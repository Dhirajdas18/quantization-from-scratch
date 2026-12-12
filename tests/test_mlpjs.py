"""site/mlp.js (the browser lab) must give the same answers as the float network in NumPy."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from q8 import data, models, site_data

SITE = Path(__file__).parents[1] / "site"
MLP_JS = SITE / "mlp.js"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def numpy_forward(layers, X):
    h = X
    for i, (W, b) in enumerate(layers):
        h = h @ W.T + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h


def _node(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(["node", "--input-type=module", "-"], input=script,
                          capture_output=True, text=True)


@needs_node
def test_mlpjs_matches_numpy(tmp_path):
    torch.manual_seed(3)
    net = models.mlp(64)
    blob, meta = site_data.weights_bin(net)
    (tmp_path / "w.bin").write_bytes(blob)
    X = np.random.default_rng(0).integers(0, 256, (6, 784)).astype(np.uint8)
    (tmp_path / "case.json").write_text(json.dumps({"meta": meta, "X": X.tolist()}))
    res = _node(f"""
import {{ readFileSync }} from "node:fs";
import {{ loadWeights, forward }} from {json.dumps(MLP_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(tmp_path / "case.json"))}, "utf8"));
const buf = readFileSync({json.dumps(str(tmp_path / "w.bin"))});
const L = loadWeights(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length), d.meta);
const run = (x) => Array.from(forward(L, Float32Array.from(x, (v) => v / 255)));
console.log(JSON.stringify(d.X.map(run)));
""")
    assert res.returncode == 0, res.stderr
    js = np.array(json.loads(res.stdout))
    layers = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in net
              if isinstance(m, torch.nn.Linear)]
    want = numpy_forward(layers, data.scale(X))
    assert np.abs(js - want).max() < 1e-4
    assert (js.argmax(1) == want.argmax(1)).all()


@needs_node
def test_mlpjs_rejects_short_buffer():
    meta = {"shapes": [[2, 3], [2]]}
    res = _node(f"""
import {{ loadWeights }} from {json.dumps(MLP_JS.as_uri())};
try {{ loadWeights(new ArrayBuffer(12), {json.dumps(meta)}); console.log("loaded"); }}
catch (e) {{ console.log("threw: " + e.message); }}
""")
    assert res.stdout.startswith("threw"), res.stdout + res.stderr


def test_weights_bin_layout():
    torch.manual_seed(0)
    net = models.mlp(8)
    blob, meta = site_data.weights_bin(net)
    assert meta["shapes"] == [[8, 784], [8], [8, 8], [8], [10, 8], [10]]
    assert len(blob) == 4 * models.n_params(net)
    assert meta["sha256"] == hashlib.sha256(blob).hexdigest()
    first = np.frombuffer(blob[:4 * 8 * 784], "<f4").reshape(8, 784)
    assert np.array_equal(first, net[0].weight.detach().numpy())


def test_grid_items():
    y = np.repeat(np.arange(10), 5)
    disagree = np.array([1, 7, 13, 44, 45])
    idx = site_data.grid_indices(y, disagree)
    assert len(idx) == 24 and len(set(idx)) == 24
    assert set(disagree[:4]) <= set(idx)
    counts = np.bincount(y[np.setdiff1d(idx, disagree[:4])], minlength=10)
    assert (counts >= 1).all()


def test_shipped_grid_and_weights():
    grid = json.loads((SITE / "data" / "grid.json").read_text())
    meta = json.loads((SITE / "weights" / "mlp-s0.json").read_text())
    blob = (SITE / "weights" / "mlp-s0.bin").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == meta["sha256"]
    assert len(blob) == 4 * 1_863_690
    assert len(grid["items"]) == 24
    assert sum(it["disagree"]["tensor"] or it["disagree"]["channel"]
               for it in grid["items"]) >= 4
    assert grid["sizes"] == {"f32": 7_457_429, "int8": 1_874_431}


def test_shipped_weights_are_seed0():
    from q8 import train
    if not (train.RUNS / f"mlp-s0-{train.run_key(train.SETTINGS['epochs'])}.pt").exists():
        pytest.skip("seed 0 not cached here (float32 training differs across CPUs)")
    blob, _ = site_data.weights_bin(train.get(0)[0])
    assert blob == (SITE / "weights" / "mlp-s0.bin").read_bytes()


@needs_node
def test_time_per_call_uses_one_block():
    # a 0.3 ms busy-wait timed as one block: close to 0.3 even where the clock is coarse
    res = _node(f"""
import {{ timePerCall }} from {json.dumps(MLP_JS.as_uri())};
let calls = 0;
const busy = () => {{ calls++; const t = performance.now(); while (performance.now() - t < 0.3); }};
const ms = timePerCall(busy, 20);
console.log(JSON.stringify([ms, calls]));
""")
    ms, calls = json.loads(res.stdout)
    assert 0.25 < ms < 0.5 and calls >= 40


def test_lab_times_after_paint():
    lab = (SITE / "lab.js").read_text()
    body = lab[lab.index("function pick("):lab.index("function buildGrid(")]
    assert "requestAnimationFrame" in body
    before = body.split("requestAnimationFrame")[0]
    assert "timePerCall(" not in before and "timeIt(" not in before

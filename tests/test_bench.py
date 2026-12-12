import builtins
import subprocess
import sys
import time

import numpy as np
import torch

from q8 import bench, models, site_data


def _net():
    torch.manual_seed(0)
    return models.mlp(32).eval()


def test_time_ms_scales():
    X = np.zeros((10, 784), np.float32)
    t = bench.time_ms(lambda x: time.sleep(0.001), X, repeats=20, warmup=1)
    assert 70 < t["median"] < 160  # 1 ms per call of 10 pictures = 100 ms per 1,000
    assert t["min"] <= t["median"] <= t["p90"]


def test_engine_set_per_call():
    v = bench.variants(_net())
    X = np.random.default_rng(0).random((8, 784), dtype=np.float32)
    for name, fn in v.items():
        if name.startswith("torch_ao_int8["):
            v["torch_f32"](X)
            fn(X)
            assert torch.backends.quantized.engine == name[len("torch_ao_int8["):-1]


def test_variants_answer_sanely():
    net = _net()
    X = np.random.default_rng(1).random((64, 784), dtype=np.float32)
    v = bench.variants(net)
    assert {"torch_f32", "numpy_f32", "numpy_int8"} <= {k for k, f in v.items() if callable(f)}
    ref = v["torch_f32"](X).argmax(1)
    for name, fn in v.items():
        if callable(fn):
            assert (fn(X).argmax(1) == ref).mean() >= 0.9, name


def test_missing_torchao_skips(monkeypatch):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("torchao"):
            raise ImportError("no torchao")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    v = bench.variants(_net())
    assert isinstance(v["torchao_w8a8"], str) and "torchao" in v["torchao_w8a8"]


def test_run_shape():
    rng = np.random.default_rng(2)
    X, y = rng.random((70, 784), dtype=np.float32), rng.integers(0, 10, 70)
    r = bench.run(_net(), X, y, batches=(1, 64), repeats={1: 3, 64: 3})
    assert set(r) >= {"env", "timing", "quality", "skipped"}
    assert r["timing"]["torch_f32"]["64"]["median"] > 0
    assert 0 <= r["quality"]["numpy_int8"]["agree"] <= 1
    assert r["env"]["threads"] == 1


def test_load_shipped_equals_bin():
    net = site_data.load_shipped()
    blob, _ = site_data.weights_bin(net)
    assert blob == (site_data.SITE / "weights" / "mlp-s0.bin").read_bytes()


def test_cli_sets_threads_before_numpy():
    code = ("import sys, q8.cli as c; c._single_thread();"
            "import os; print(os.environ['VECLIB_MAXIMUM_THREADS'], 'numpy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["1", "False"]

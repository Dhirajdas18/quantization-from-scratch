"""Core ML and MLX (Apple only): same answers as the float network before anything is timed."""

import sys

import numpy as np
import pytest
import torch

from q8 import models

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Core ML and MLX need macOS")


def _net():
    torch.manual_seed(0)
    return models.mlp(64).eval()


def _X(n, seed=0):
    return np.random.default_rng(seed).random((n, 784), dtype=np.float32)


def _ref(net, X):
    with torch.no_grad():
        return net(torch.from_numpy(X)).numpy()


def test_mlx_padding_keeps_answers():
    from q8 import apple
    net, X = _net(), _X(20)
    fns = apple.mlx_variants(net)
    np.testing.assert_allclose(fns["mlx_f32[cpu]"](X), _ref(net, X), atol=1e-4)


def test_coreml_f32_cpu_matches_torch(tmp_path):
    from q8 import apple
    net, X = _net(), _X(8)
    fns = apple.coreml_variants(net, 8, _X(64, seed=1), tmp_path)
    np.testing.assert_allclose(fns["coreml_f32[cpu]"](X), _ref(net, X), atol=1e-4)


def test_every_variant_agrees_with_float(tmp_path):
    from q8 import apple
    net, X = _net(), _X(64)
    fns = {**apple.coreml_variants(net, 64, _X(64, seed=1), tmp_path), **apple.mlx_variants(net)}
    assert {"coreml_w8a8[ne]", "coreml_f16[gpu]", "mlx_q8[gpu]"} <= set(fns)
    top = _ref(net, X).argmax(1)
    for k, f in fns.items():
        assert (f(X).argmax(1) == top).mean() >= 0.9, k


def test_calibration_never_sees_scored_pictures(tmp_path, monkeypatch):
    """Activation ranges come from the calibration pictures passed in, nothing else."""
    from q8 import apple
    seen = []
    real = apple._calibration
    monkeypatch.setattr(apple, "_calibration", lambda Xcal, b: seen.append(Xcal) or real(Xcal, b))
    cal = _X(64, seed=7)
    apple.coreml_variants(_net(), 8, cal, tmp_path)
    assert len(seen) == 1 and seen[0] is cal


def test_calibration_covers_every_picture():
    from q8 import apple
    cal = _X(10)
    for b in (1, 3, 64):
        batches = apple._calibration(cal, b)
        X = np.concatenate([d["x"] for d in batches])
        assert all(d["x"].shape == (b, 784) for d in batches)
        assert {r.tobytes() for r in X} == {r.tobytes() for r in cal}

"""Weight-only rounding to b bits must equal PyTorch's fake quantisation to the last bit."""

import numpy as np
import pytest
import torch

from q8 import fewbits as fb
from q8 import models

BITS = (8, 6, 4, 3, 2)


def _w(seed=0, shape=(64, 100)):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32) * 0.05


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("per_channel", [False, True])
def test_matches_torch_fake_quant(bits, per_channel):
    W = _w(bits)
    W_hat, _, s = fb.fake(W, bits, per_channel)
    t = torch.from_numpy(W)
    m = fb.qmax(bits)
    if per_channel:
        want = torch.fake_quantize_per_channel_affine(
            t, torch.from_numpy(s), torch.zeros(len(s), dtype=torch.int32), 0, -m, m)
    else:
        want = torch.fake_quantize_per_tensor_affine(t, float(s[0]), 0, -m, m)
    assert np.array_equal(W_hat, want.numpy())


@pytest.mark.parametrize("bits", BITS)
def test_q_range_narrow(bits):
    for pc in (False, True):
        _, q, _ = fb.fake(_w(1), bits, pc)
        m = 2 ** (bits - 1) - 1
        assert q.min() >= -m and q.max() <= m and np.abs(q).max() == m  # never -2^(b-1)


def test_two_bits_is_three_levels():
    W_hat, q, s = fb.fake(_w(2), 2, False)
    assert set(np.unique(q)) == {-1, 0, 1}
    assert set(np.unique(W_hat)) == {-s[0], 0, s[0]}


def test_pct100_is_max():
    W = _w(3)
    _, _, s = fb.fake(W, 4, False, pct=100.0)
    assert s[0] == np.float32(np.abs(W).max() / np.float32(7))


def test_clip_per_row_axis():
    W = _w(4)
    W[5, 7] = 10.0  # one huge weight in row 5
    _, _, s100 = fb.fake(W, 4, True)
    _, _, s99 = fb.fake(W, 4, True, pct=99.0)
    assert s100[5] > 1.0 and s99[5] < 0.05  # clipping removes the outlier from row 5's scale
    others = np.arange(len(W)) != 5
    assert np.all(s100[others] < 0.05)
    _, q, _ = fb.fake(W, 4, True, pct=99.0)
    assert q[5, 7] == 7  # the outlier itself is clamped to the top level


def test_error_falls_with_bits():
    W = _w(5)
    err = [np.linalg.norm(fb.fake(W, b, False)[0] - W) for b in (2, 3, 4, 6, 8)]
    assert err == sorted(err, reverse=True)


def test_forward_matches_torch():
    torch.manual_seed(0)
    net = models.mlp(32).eval()
    X = np.random.default_rng(0).random((20, 784), dtype=np.float32)
    with torch.no_grad():
        want = net(torch.from_numpy(X)).numpy()
    got = fb.forward(fb.float_layers(net), X)
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_fake_layers_keeps_biases():
    torch.manual_seed(1)
    net = models.mlp(32).eval()
    fl = fb.float_layers(net)
    for (W, b), (Wh, bh) in zip(fl, fb.fake_layers(fl, 3, True), strict=True):
        assert bh is b and Wh.shape == W.shape and not np.array_equal(Wh, W)

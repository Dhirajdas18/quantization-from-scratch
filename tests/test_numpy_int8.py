import numpy as np
import pytest
import torch

from q8 import data, models, quant, train
from q8 import numpy_int8 as ni

SCHEMES = {"tensor": (False, quant.quantize), "channel": (True, quant.quantize_per_channel)}


def _torch_layers(q):
    return [m for m in q.modules() if isinstance(m, torch.ao.nn.quantized.dynamic.Linear)]


def test_worked_example():
    q, s = ni.quantize_weights(np.array([[0.30, -0.12, 0.05, -0.27]], np.float32), False)
    assert q.tolist() == [[127, -51, 21, -115]]
    assert s[0] == pytest.approx(np.float32(0.30) / 127.5, rel=1e-12)


def test_round_half_even():
    h = np.array([[0.0, 255.0, 2.5, 3.5]], np.float32)  # scale exactly 1.0
    s, zp = ni.input_qparams(h)
    assert (s, zp) == (1.0, 0)
    assert ni.quantize_input(h, s, zp).tolist() == [[0, 255, 2, 4]]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_weights_equal_torch(scheme):
    per_channel, make = SCHEMES[scheme]
    torch.manual_seed(1)
    net = models.mlp(64)
    for (qw, sw, _), m in zip(ni.from_float(net, per_channel), _torch_layers(make(net)),
                              strict=True):
        w = m.weight()
        assert np.array_equal(qw, w.int_repr().numpy())
        want = w.q_per_channel_scales().numpy() if per_channel else np.array([w.q_scale()])
        assert np.array_equal(sw, want)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("batch", [1, 256])
def test_forward_equal_torch(scheme, batch):
    per_channel, make = SCHEMES[scheme]
    torch.manual_seed(2)
    net = models.mlp(64)
    X = np.random.default_rng(batch).random((batch, 784), dtype=np.float32)
    assert np.array_equal(ni.forward(ni.from_float(net, per_channel), X),
                          quant.predict(make(net), X))


def test_zero_input_matches_torch():
    assert ni.input_qparams(np.zeros((1, 5), np.float32)) == (0.1, 0)
    torch.manual_seed(0)
    net = models.mlp(16)
    X = np.zeros((1, 784), np.float32)
    assert np.array_equal(ni.forward(ni.from_float(net, False), X),
                          quant.predict(quant.quantize(net), X))


def test_negative_input_qparams():
    h = np.full((1, 5), -0.3, np.float32)
    s, zp = torch._choose_qparams_per_tensor(torch.from_numpy(h), False)
    assert ni.input_qparams(h) == (pytest.approx(s, rel=1e-7), zp) and zp == 255


def test_zero_row_per_channel():
    torch.manual_seed(0)
    net = models.mlp(16)
    with torch.no_grad():
        net[2].weight[3] = 0
    X = np.random.default_rng(0).random((4, 784), dtype=np.float32)
    assert np.array_equal(ni.forward(ni.from_float(net, True), X),
                          quant.predict(quant.quantize_per_channel(net), X))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("seed", range(5))
def test_trained_bit_equal(scheme, seed):
    if not (train.RUNS / f"mlp-s{seed}-{train.run_key(train.SETTINGS['epochs'])}.pt").exists():
        pytest.skip(f"seed {seed} not cached here")
    per_channel, make = SCHEMES[scheme]
    net, _ = train.get(seed)
    X, _ = data.splits()["test"]
    assert np.array_equal(ni.forward(ni.from_float(net, per_channel), X),
                          quant.predict(make(net), X))


@pytest.mark.skipif(not {"fbgemm", "x86"} & set(torch.backends.quantized.supported_engines),
                    reason="no fbgemm/x86 int8 engine here")
def test_reduce_range_matches_fbgemm():
    engine = "x86" if "x86" in torch.backends.quantized.supported_engines else "fbgemm"
    torch.manual_seed(3)
    net = models.mlp(64)
    X = np.random.default_rng(0).random((64, 784), dtype=np.float32)
    old = quant.ENGINE
    try:
        quant.ENGINE = engine
        want = quant.predict(quant.quantize(net), X)
    finally:
        quant.ENGINE = old
    assert np.allclose(ni.forward(ni.from_float(net, False), X, reduce_range=True), want,
                       atol=1e-5)


def test_fake_forward_extremes():
    torch.manual_seed(4)
    net = models.mlp(32)
    X = np.random.default_rng(1).random((50, 784), dtype=np.float32)
    f = ni.float_layers(net)
    assert np.allclose(ni.fake_forward(f, X, weights=False, inputs=False),
                       quant.predict(net, X), atol=1e-5)
    for pc in (False, True):
        assert np.allclose(ni.fake_forward(f, X, weights=True, inputs=True, per_channel=pc),
                           ni.forward(ni.from_float(net, pc), X), atol=1e-4)

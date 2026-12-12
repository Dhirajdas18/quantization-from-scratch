import numpy as np
import pytest
import torch

from q8 import models, quant


def test_raw_bytes_post_net():
    assert quant.raw_bytes(1_861_632, 2_058, 32, 0) == 7_454_760
    assert quant.raw_bytes(1_861_632, 2_058, 8, 3) == 1_869_876


def test_int8_state_about_4x_smaller():
    torch.manual_seed(0)
    net = models.mlp()
    r = quant.state_bytes(net) / quant.state_bytes(quant.quantize(net))
    assert 3.9 < r < 4.0


def test_quantize_leaves_float_untouched():
    torch.manual_seed(0)
    net = models.mlp(32)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    quant.quantize(net)
    assert all(isinstance(m, torch.nn.Linear) for m in net if not isinstance(m, torch.nn.ReLU))
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())


def test_quantize_requires_qnnpack(monkeypatch):
    monkeypatch.setattr(quant, "engines", lambda: ["none"])
    with pytest.raises(RuntimeError, match="qnnpack"):
        quant.quantize(models.mlp(32))


def test_agreement_ties():
    a = np.array([[1.0, 1.0, 0.0]])
    b = np.array([[1.0, 0.0, 0.0]])
    assert quant.agreement(a, b) == 1.0


def test_int8_close_to_float():
    torch.manual_seed(0)
    net = models.mlp(256).eval()
    X = np.random.default_rng(0).random((256, 784), dtype=np.float32)
    assert quant.agreement(quant.predict(net, X), quant.predict(quant.quantize(net), X)) > 0.9

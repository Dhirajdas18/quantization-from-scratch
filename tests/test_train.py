import numpy as np
import pytest
import torch

from q8 import data, models, train


def test_best_epoch_first_min():
    assert train.best_epoch([0.5, 0.3, 0.3, 0.4]) == 2


def test_cache_key_changes_with_epochs():
    s = train.SETTINGS
    assert train.cache_key(**{**s, "epochs": 5}) != train.cache_key(**{**s, "epochs": 6})


def test_run_key_width_only_when_not_default():
    assert train.run_key(10) == train.cache_key(**{**train.SETTINGS, "epochs": 10})
    assert train.run_key(10, width=32) != train.run_key(10)


@pytest.mark.skipif(not data.available(), reason="Fashion-MNIST not cached")
def test_fit_lowers_loss_on_small_slice():
    s = data.splits()
    tr = tuple(a[:2000] for a in s["train"])
    va = tuple(a[:500] for a in s["val"])
    torch.manual_seed(0)
    hist = train.fit(models.mlp(32), tr, va, seed=0, epochs=2, batch=128, lr=1e-3)
    assert hist["train"][1] < hist["train"][0]
    assert len(hist["val"]) == 2 and 0 <= min(hist["val_acc"]) <= 1
    assert np.isfinite(hist["val"]).all()

import torch

from q8 import models


def test_param_count():
    assert models.n_params(models.mlp()) == 1_863_690


def test_forward_shape():
    assert models.mlp()(torch.zeros(3, 784)).shape == (3, 10)


def test_width_changes_hidden_layers():
    assert models.n_params(models.mlp(32)) == 784 * 32 + 32 + 32 * 32 + 32 + 32 * 10 + 10

import numpy as np
import torch

from q8 import data, models, plots, train


def test_disagreements_chart_when_copies_always_agree(tmp_path, monkeypatch):
    X = np.zeros((20, 784), np.float32)  # all-black pictures: both copies give the same answer
    monkeypatch.setattr(data, "splits", lambda: {"test": (X, np.zeros(20, np.int64))})

    def get(seed):
        torch.manual_seed(seed)
        return models.mlp(16).eval(), {}

    monkeypatch.setattr(train, "get", get)
    plots.disagreements(tmp_path, 0)
    assert (tmp_path / "t1_disagree.png").exists()

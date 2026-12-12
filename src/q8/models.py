"""The post's network: 784 pixels -> 1024 -> 1024 -> 10 classes, ReLU between, 1,863,690 numbers."""

from torch import nn


def mlp(width: int = 1024) -> nn.Sequential:
    return nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, 10))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

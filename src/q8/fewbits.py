"""Rounding only the weights to b bits (2 to 8), to see where accuracy breaks.

Symmetric, zero point 0, narrow range: q in [-qmax, qmax] with qmax = 2^(b-1) - 1, so 2 bits gives
the three levels {-s, 0, s}. Scale s = c / qmax, one per layer or one per output row, where c is
max |w| or, to stop one outlier stretching the grid, a percentile of |w| (weights beyond it are
clamped to the top level). The weights are then put back as float32 q * s and the network runs in
float: this measures the rounding of weights alone. Same rounding as PyTorch's fake quantisation:
half to even of w * float32(1/s).
"""

import numpy as np
from torch import nn

EPS = np.float32(2.0 ** -23)  # floor on a scale, so an all-zero row gives q = 0, not a division error


def qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def fake(W: np.ndarray, bits: int, per_channel: bool, pct: float = 100.0
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rounded weights float32, q, scales float32 of shape (1,) or (rows,))."""
    W = np.asarray(W, np.float32)
    a = np.abs(W)
    axis = 1 if per_channel else None
    c = a.max(axis=axis) if pct >= 100 else np.percentile(a.astype(np.float64), pct, axis=axis)
    c = np.atleast_1d(np.asarray(c, np.float32))
    m = qmax(bits)
    s = np.maximum(c / np.float32(m), EPS).astype(np.float32)
    inv = (np.float32(1) / s)[:, None] if per_channel else np.float32(1) / s[0]
    q = np.clip(np.round(W * inv), -m, m)
    W_hat = q.astype(np.float32) * (s[:, None] if per_channel else s[0])
    return W_hat.astype(np.float32), q.astype(np.int32), s


def float_layers(net: nn.Module) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in net.modules()
            if isinstance(m, nn.Linear)]


def fake_layers(layers: list[tuple], bits: int, per_channel: bool, pct: float = 100.0
                ) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(fake(W, bits, per_channel, pct)[0], b) for W, b in layers]


def forward(layers: list[tuple], X: np.ndarray) -> np.ndarray:
    """float32 logits: dense, ReLU between layers."""
    h = np.asarray(X, np.float32)
    for i, (W, b) in enumerate(layers):
        h = h @ W.T + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h

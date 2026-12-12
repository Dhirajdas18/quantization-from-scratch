"""PyTorch's dynamic int8 Linear (qnnpack engine), rebuilt in NumPy step by step.

Weights: symmetric int8, scale s = max|w| / 127.5 per layer (or per output row), zero point 0.
Inputs: re-measured for every batch: the range [min(0, h.min()), max(0, h.max())] is spread over
0..255 (uint8) with a zero point so that 0.0 is exact. Then the integers are multiplied and summed
exactly (int32), and the sum is scaled back to float: out = acc * (s_x * s_w) + b.
Rounding is half to even of x * (1/s), as PyTorch does; every float step is float32.
"""

import numpy as np
from torch import nn

EPS = np.finfo(np.float32).eps  # PyTorch's floor on a weight scale (an all-zero row)


def quantize_weights(W: np.ndarray, per_channel: bool) -> tuple[np.ndarray, np.ndarray]:
    """int8 q and float64 scales (shape (1,) per layer, (out,) per row)."""
    W = np.asarray(W, np.float32)
    big = np.abs(W).max(axis=1) if per_channel else np.abs(W).max().reshape(1)
    s = np.maximum(big / np.float32(127.5), EPS).astype(np.float32)  # float32 maths, as torch
    inv = np.float32(1) / s  # torch multiplies by 1/s, which can land just off a .5 tie
    q = np.clip(np.round(W * (inv[:, None] if per_channel else inv[0])), -128, 127)
    return q.astype(np.int8), s.astype(np.float64)


def input_qparams(h: np.ndarray, reduce_range: bool = False) -> tuple[float, int]:
    """Scale and zero point for one batch of layer inputs (uint8; 0..127 with reduce_range)."""
    qmax = 127 if reduce_range else 255
    lo, hi = min(0.0, float(h.min())), max(0.0, float(h.max()))
    if hi == lo:
        return 0.1, 0
    s = (hi - lo) / qmax
    return s, int(np.clip(round(-lo / s), 0, qmax))


def quantize_input(h: np.ndarray, s: float, zp: int, reduce_range: bool = False) -> np.ndarray:
    qmax = 127 if reduce_range else 255
    inv = np.float32(1) / np.float32(s)  # multiply by 1/s in float32, as torch does
    return np.clip(np.round(h * inv) + zp, 0, qmax).astype(np.int32)


def linear(h: np.ndarray, qw: np.ndarray, sw: np.ndarray, b: np.ndarray,
           reduce_range: bool = False) -> np.ndarray:
    s, zp = input_qparams(h, reduce_range)
    acc = (quantize_input(h, s, zp, reduce_range) - zp) @ qw.astype(np.int32).T  # exact integers
    scale = np.float32(s) * sw.astype(np.float32)
    return acc.astype(np.float32) * scale + b


def from_float(net: nn.Module, per_channel: bool) -> list[tuple]:
    """(q, scales, bias) per Linear layer, quantised by hand from the float weights."""
    out = []
    for m in net.modules():
        if isinstance(m, nn.Linear):
            q, s = quantize_weights(m.weight.detach().numpy(), per_channel)
            out.append((q, s, m.bias.detach().numpy()))
    return out


def forward(layers: list[tuple], X: np.ndarray, reduce_range: bool = False) -> np.ndarray:
    """Logits for the batch X (the input scale of each layer comes from this whole batch)."""
    h = np.asarray(X, np.float32)
    for i, (qw, sw, b) in enumerate(layers):
        h = linear(h, qw, sw, b, reduce_range)
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h


def float_layers(net: nn.Module) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in net.modules()
            if isinstance(m, nn.Linear)]


def fake_forward(layers: list[tuple], X: np.ndarray, weights: bool, inputs: bool,
                 per_channel: bool = False) -> np.ndarray:
    """Float maths with either rounding switched on or off, to see what each one costs:
    weights -> s * q in place of W; inputs -> each layer's input snapped to its 8-bit grid."""
    h = np.asarray(X, np.float32)
    for i, (W, b) in enumerate(layers):
        if weights:
            q, s = quantize_weights(W, per_channel)
            W = q.astype(np.float32) * (s.astype(np.float32)[:, None] if per_channel
                                        else np.float32(s[0]))
        if inputs:
            sx, zp = input_qparams(h)
            h = (quantize_input(h, sx, zp) - zp).astype(np.float32) * np.float32(sx)
        h = h @ W.T + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h

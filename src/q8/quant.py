"""int8 copies of a trained net with PyTorch's dynamic quantisation, file sizes, and agreement.

quantize_dynamic stores each Linear weight as int8 with one float scale per layer (per-tensor
symmetric) and quantises the layer's input to uint8 on the fly for every batch. On Apple Silicon
the only int8 engine PyTorch ships is qnnpack, so it is set explicitly.
"""

import io

import numpy as np
import torch
from torch import nn
from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

ENGINE = "qnnpack"


def engines() -> list[str]:
    return list(torch.backends.quantized.supported_engines)


def quantize(net: nn.Module) -> nn.Module:
    """The post's call, on a copy: the float net is left as it was."""
    if ENGINE not in engines():
        raise RuntimeError(f"this torch build has no {ENGINE} int8 engine (has {engines()})")
    torch.backends.quantized.engine = ENGINE
    return quantize_dynamic(net, {nn.Linear}, dtype=torch.qint8, inplace=False)


def quantize_per_channel(net: nn.Module) -> nn.Module:
    """Same, but one weight scale per output row instead of one per layer."""
    quantize(nn.Sequential())  # engine check and selection
    return quantize_dynamic(net, {nn.Linear: per_channel_dynamic_qconfig}, dtype=torch.qint8,
                            inplace=False)


def state_bytes(m: nn.Module) -> int:
    """The post's size rule: bytes of torch.save(state_dict)."""
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell()


def raw_bytes(weights: int, biases: int, bits: int, scales: int) -> int:
    """Bytes the numbers themselves need: packed weights, float32 biases and float32 scales."""
    return weights * bits // 8 + 4 * biases + 4 * scales


def predict(m: nn.Module, X: np.ndarray) -> np.ndarray:
    """Logits, float32, on 1 thread (the post's setting)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            return m(torch.from_numpy(X)).numpy()
    finally:
        torch.set_num_threads(threads)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Share of rows whose top class (first argmax) is the same."""
    return float((a.argmax(1) == b.argmax(1)).mean())

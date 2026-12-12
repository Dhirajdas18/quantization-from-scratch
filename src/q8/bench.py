"""Time float32 against every 8-bit path on one CPU thread, and check each one's answers.

Every variant is a function from pictures (N, 784) float32 to logits (N, 10). A variant that
cannot run on this machine is a string saying why. Time is reported per 1,000 pictures.
"""

import copy
import platform
import subprocess
import time
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from q8 import numpy_int8 as ni
from q8 import quant

REPEATS = {1: 1000, 64: 50, 1000: 50}


def _torch_fn(m: nn.Module, engine: str | None = None) -> Callable:
    """Each 8-bit variant selects its own engine on every call (the default, "none", cannot be
    selected back), so no variant runs on another one's engine."""
    def fn(X: np.ndarray) -> np.ndarray:
        if engine:
            torch.backends.quantized.engine = engine
        with torch.no_grad():
            return m(torch.from_numpy(X)).numpy()
    return fn


def _ao(net: nn.Module, engine: str) -> Callable:
    torch.backends.quantized.engine = engine
    q = torch.ao.quantization.quantize_dynamic(net, {nn.Linear}, dtype=torch.qint8)
    return _torch_fn(q, engine)


def _torchao(net: nn.Module, config: str) -> Callable | str:
    try:
        from torchao.quantization import (
            Int8DynamicActivationInt8WeightConfig,
            Int8WeightOnlyConfig,
            quantize_,
        )
    except ImportError as e:
        return f"torchao not importable: {e}"
    m = copy.deepcopy(net)
    cfg = {"w8a8": Int8DynamicActivationInt8WeightConfig, "w8": Int8WeightOnlyConfig}[config]
    quantize_(m, cfg())
    return _torch_fn(m)


def variants(net: nn.Module) -> dict[str, Callable | str]:
    net = net.eval()
    fl = ni.float_layers(net)
    q8 = ni.from_float(net, False)

    def numpy_f32(X):
        h = X
        for i, (W, b) in enumerate(fl):
            h = h @ W.T + b
            h = np.maximum(h, 0) if i < len(fl) - 1 else h
        return h

    out: dict[str, Callable | str] = {"torch_f32": _torch_fn(net)}
    for e in quant.engines():
        if e != "none":
            out[f"torch_ao_int8[{e}]"] = _ao(net, e)
    out["torchao_w8a8"] = _torchao(net, "w8a8")
    out["torchao_w8"] = _torchao(net, "w8")
    out["numpy_f32"] = numpy_f32
    out["numpy_int8"] = lambda X: ni.forward(q8, X)
    return out


def time_ms(fn: Callable, X: np.ndarray, repeats: int, warmup: int = 5) -> dict[str, float]:
    """Median, min and 90th percentile time of fn(X), in ms per 1,000 pictures."""
    for _ in range(warmup):
        fn(X)
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn(X)
        ts.append(time.perf_counter() - t)
    per = np.array(ts) * 1e3 * 1000 / len(X)
    return {"median": float(np.median(per)), "min": float(per.min()),
            "p90": float(np.percentile(per, 90))}


def _cpu() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def env() -> dict:
    blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    try:
        import torchao
        ao = torchao.__version__
    except ImportError:
        ao = None
    return {"system": platform.system(), "machine": platform.machine(), "cpu": _cpu(),
            "torch": torch.__version__, "torchao": ao, "numpy": np.__version__,
            "numpy_blas": blas.get("name"), "engines": quant.engines(),
            "threads": torch.get_num_threads()}


def run(net: nn.Module, X: np.ndarray, y: np.ndarray, batches=(1, 64, 1000),
        repeats: dict | None = None, threads: int = 1) -> dict:
    """Two timing passes (fixed order, then reversed); each variant keeps its slower median.
    threads: PyTorch CPU threads (1 = the post's setting; os.cpu_count() = every core)."""
    torch.set_num_threads(threads)
    repeats = repeats or REPEATS
    v = variants(net)
    ok = {k: f for k, f in v.items() if callable(f)}
    f32 = ok["torch_f32"](X).argmax(1)
    quality = {k: {"acc": float((f(X).argmax(1) == y).mean()),
                   "agree": float((f(X).argmax(1) == f32).mean())} for k, f in ok.items()}
    timing: dict = {k: {} for k in ok}
    for b in batches:
        Xb = X[:b]
        passes = [{k: time_ms(ok[k], Xb, repeats[b]) for k in order}
                  for order in (list(ok), list(ok)[::-1])]
        for k in ok:
            timing[k][str(b)] = max((p[k] for p in passes), key=lambda t: t["median"])
    return {"env": env(), "timing": timing, "quality": quality,
            "skipped": {k: f for k, f in v.items() if isinstance(f, str)},
            "rule": f"{threads} thread(s); 5 warm-up calls; median of repeats; slower of 2 passes"}

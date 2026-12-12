"""The same network through Apple's own tools: Core ML (CPU, graphics chip, Neural Engine) and MLX
(CPU, graphics chip), in float and 8-bit. Timed with q8.bench's rule; macOS only.

Core ML: float32 (CPU only: the other units would run float16), float16, int8 weights, and int8
weights + inputs (input ranges calibrated on training pictures). MLX: float32 and 8-bit weights
(groups of 64). MLX groups need a row length divisible by 64 and 784 is not, so every picture gets
48 zero pixels and the first layer 48 zero columns: the answers are unchanged.
"""

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from q8 import bench

PAD = 832  # 13 x 64


def _calibration(Xcal: np.ndarray, b: int) -> list[dict]:
    """Every calibration picture once, in batches of b (Core ML's model has a fixed batch); the
    last batch, or a batch larger than Xcal, is filled up by repeating pictures."""
    n = -(-len(Xcal) // b)
    X = np.resize(Xcal, (n * b, Xcal.shape[1]))
    return [{"x": X[i * b:(i + 1) * b]} for i in range(n)]


def coreml_variants(net: nn.Module, b: int, Xcal: np.ndarray, tmp: Path) -> dict[str, Callable]:
    """Core ML models for a fixed batch of b pictures (the Neural Engine wants fixed shapes)."""
    import coremltools as ct
    import coremltools.optimize as cto
    from coremltools.optimize.coreml import experimental as exp

    warnings.simplefilter("ignore")
    traced = torch.jit.trace(net.eval(), torch.zeros(b, 784))
    common = {"inputs": [ct.TensorType(name="x", shape=(b, 784))], "convert_to": "mlprogram",
              "minimum_deployment_target": ct.target.macOS15}
    f32 = ct.convert(traced, compute_precision=ct.precision.FLOAT32, **common)
    f16 = ct.convert(traced, **common)
    w8cfg = cto.coreml.OptimizationConfig(global_config=cto.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8"))
    a8cfg = cto.coreml.OptimizationConfig(
        global_config=exp.OpActivationLinearQuantizerConfig(mode="linear_symmetric"))
    w8 = cto.coreml.linear_quantize_weights(f16, w8cfg)
    w8a8 = cto.coreml.linear_quantize_weights(
        exp.linear_quantize_activations(f16, a8cfg, _calibration(Xcal, b)), w8cfg)
    units = {"cpu": ct.ComputeUnit.CPU_ONLY, "gpu": ct.ComputeUnit.CPU_AND_GPU,
             "ne": ct.ComputeUnit.CPU_AND_NE}
    out = {}
    for kind, m in (("f32", f32), ("f16", f16), ("w8", w8), ("w8a8", w8a8)):
        path = Path(tmp) / f"{kind}-b{b}.mlpackage"
        m.save(str(path))
        for u, cu in units.items():
            if kind == "f32" and u != "cpu":
                continue
            loaded = ct.models.MLModel(str(path), compute_units=cu)
            name = loaded.get_spec().description.output[0].name
            out[f"coreml_{kind}[{u}]"] = (lambda mm, nm: lambda X: mm.predict({"x": X})[nm])(
                loaded, name)
    return out


def mlx_variants(net: nn.Module) -> dict[str, Callable]:
    import mlx.core as mx
    import mlx.nn as mnn

    lin = [m for m in net.modules() if isinstance(m, nn.Linear)]
    sizes = [PAD] + [m.out_features for m in lin]
    out = {}
    for q in (False, True):
        layers = []
        for i, m in enumerate(lin):
            layer = mnn.Linear(sizes[i], sizes[i + 1])
            W = m.weight.detach().numpy()
            layer.weight = mx.array(np.pad(W, ((0, 0), (0, PAD - 784))) if i == 0 else W)
            layer.bias = mx.array(m.bias.detach().numpy())
            layers += [layer, mnn.ReLU()] if i < len(lin) - 1 else [layer]
        model = mnn.Sequential(*layers)
        if q:
            mnn.quantize(model, group_size=64, bits=8)
        mx.eval(model.parameters())
        for dev_name, dev in (("cpu", mx.cpu), ("gpu", mx.gpu)):
            def fn(X, model=model, dev=dev):
                with mx.stream(dev):
                    z = model(mx.pad(mx.array(X), [(0, 0), (0, PAD - 784)]))
                    mx.eval(z)
                return np.array(z)
            out[f"mlx_{'q8' if q else 'f32'}[{dev_name}]"] = fn
    return out


def run(net: nn.Module, X: np.ndarray, y: np.ndarray, Xcal: np.ndarray, tmp: Path,
        batches=(1, 64, 1000)) -> dict:
    """q8.bench's rule (warm-up 5, median, slower of 2 passes). torch_f32 is here as the answer key
    and a same-process reference; its matrix maths runs in Accelerate, which set_num_threads does
    not limit, so it is not a one-thread timing (that is `q8 bench --threads 1`). Core ML and MLX
    pick their own threads and chips."""
    import coremltools as ct
    import mlx.core as mx

    torch.set_num_threads(1)
    net = net.eval()
    mlx = mlx_variants(net)
    timing, quality, agree_1k = {}, {}, {}
    for b in batches:
        fns = {"torch_f32": bench._torch_fn(net),  # same code as q8.bench's baseline
               **coreml_variants(net, b, Xcal, tmp), **mlx}
        if b == 1000:  # answers on every test picture, in calls of 1,000
            z = {k: np.concatenate([f(X[i:i + b]) for i in range(0, len(X), b)])
                 for k, f in fns.items()}
            ref = z["torch_f32"]
            quality = {k: {"acc": float((v.argmax(1) == y).mean()),
                           "agree": float((v.argmax(1) == ref.argmax(1)).mean()),
                           # how far the raw scores move; float32 Core ML should be ~1e-5
                           "max_abs_logit_diff": float(np.abs(v - ref).max())}
                       for k, v in z.items()}
        # each batch size is its own Core ML model: check its answers on the first 1,000 too
        top1k = {k: np.concatenate([f(X[i:i + b]) for i in range(0, 1000, b)]).argmax(1)
                 for k, f in fns.items()}
        agree_1k[str(b)] = {k: float((t == top1k["torch_f32"]).mean()) for k, t in top1k.items()}
        passes = [{k: bench.time_ms(fns[k], X[:b], bench.REPEATS[b]) for k in order}
                  for order in (list(fns), list(fns)[::-1])]
        for k in fns:
            timing.setdefault(k, {})[str(b)] = max((p[k] for p in passes),
                                                   key=lambda t: t["median"])
    return {"env": {**bench.env(), "coremltools": ct.__version__, "mlx": mx.__version__},
            "timing": timing, "quality": quality, "agree_first_1000_by_batch": agree_1k,
            "rule": "5 warm-up calls; median of repeats; slower of 2 passes; torch_f32 is a "
                    "same-process reference with Accelerate's default threads (not 1 thread); "
                    "Core ML and MLX choose their own threads and chips; Core ML "
                    "calibrated on 256 training pictures"}

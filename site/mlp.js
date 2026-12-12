// The float32 network in the browser: same layers as q8/models.py (784 -> 1024 -> 1024 -> 10, ReLU).
// Weights arrive as one little-endian float32 file, layer order W1, b1, W2, b2, W3, b3.

export function loadWeights(buffer, meta) {
  const sizes = meta.shapes.map((s) => s.reduce((a, b) => a * b, 1));
  const total = sizes.reduce((a, b) => a + b, 0);
  if (buffer.byteLength !== 4 * total) {
    throw new Error(`weight file has ${buffer.byteLength} bytes, expected ${4 * total}`);
  }
  const all = new Float32Array(buffer);
  const parts = [];
  let at = 0;
  for (const n of sizes) { parts.push(all.subarray(at, at + n)); at += n; }
  const layers = [];
  for (let i = 0; i < parts.length; i += 2) {
    const [out, inp] = meta.shapes[i];
    layers.push({ W: parts[i], b: parts[i + 1], out, inp });
  }
  return layers;
}

function dense({ W, b, out, inp }, x, relu) {
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let s = b[o];
    for (let i = 0, r = o * inp; i < inp; i++) s += W[r + i] * x[i];
    y[o] = relu && s < 0 ? 0 : s;
  }
  return y;
}

// x: Float32Array(784), pixels in [0, 1]. Returns the 10 logits.
export function forward(layers, x) {
  return layers.reduce((h, L, i) => dense(L, h, i < layers.length - 1), x);
}

export function softmax(logits) {
  const m = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// Average ms per call of fn, timed as one block of calls lasting at least minMs: browsers may
// coarsen performance.now() to 0.1-1 ms, too coarse to time a single call.
export function timePerCall(fn, minMs = 30) {
  let n = 0;
  const t = performance.now();
  let dt = 0;
  do { fn(); n++; dt = performance.now() - t; } while (dt < minMs);
  return dt / n;
}

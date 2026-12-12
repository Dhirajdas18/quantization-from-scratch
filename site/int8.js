// PyTorch's dynamic int8 dense layer (qnnpack), as rebuilt in q8/numpy_int8.py, for one picture.
// Every float step is float32 (Math.fround); rounding is half to even; integer sums are exact.
const f = Math.fround;
const EPS = f(2 ** -23); // PyTorch's floor on a weight scale

export function roundHalfEven(x) {
  const lo = Math.floor(x), d = x - lo;
  if (d < 0.5) return lo;
  if (d > 0.5) return lo + 1;
  return lo % 2 === 0 ? lo : lo + 1;
}

// Pixels 0..255 to inputs in [0, 1], the same float32 values as uint8 / 255 in NumPy.
export function pixelsToInput(px) {
  return Float32Array.from(px, (v) => v / 255);
}

// Weights to int8 with one scale per layer, or one per output row (perChannel).
export function quantizeLayers(layers, perChannel) {
  return layers.map(({ W, b, out, inp }) => {
    const big = new Float32Array(perChannel ? out : 1);
    for (let o = 0; o < out; o++) {
      for (let i = 0, r = o * inp; i < inp; i++) {
        const a = Math.abs(W[r + i]), k = perChannel ? o : 0;
        if (a > big[k]) big[k] = a;
      }
    }
    const s = Float32Array.from(big, (m) => Math.max(f(m / f(127.5)), EPS));
    const inv = Float32Array.from(s, (v) => f(1 / v));
    const q = new Int8Array(out * inp);
    for (let o = 0; o < out; o++) {
      const k = perChannel ? o : 0;
      for (let i = 0, r = o * inp; i < inp; i++) {
        q[r + i] = Math.min(127, Math.max(-128, roundHalfEven(f(W[r + i] * inv[k]))));
      }
    }
    return { q, s, b, out, inp, perChannel };
  });
}

function linear({ q, s, b, out, inp, perChannel }, h) {
  let lo = 0, hi = 0;
  for (const v of h) { if (v < lo) lo = v; if (v > hi) hi = v; }
  let sx = 0.1, zp = 0;
  if (hi !== lo) {
    sx = (hi - lo) / 255;
    zp = Math.min(255, Math.max(0, roundHalfEven(-lo / sx)));
  }
  const inv = f(1 / f(sx));
  const qx = Int32Array.from(h, (v) => Math.min(255, Math.max(0, roundHalfEven(f(v * inv)) + zp)) - zp);
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let acc = 0;
    for (let i = 0, r = o * inp; i < inp; i++) acc += qx[i] * q[r + i];
    const scale = f(f(sx) * s[perChannel ? o : 0]);
    y[o] = f(f(f(acc) * scale) + b[o]);
  }
  return y;
}

// x: Float32Array(784) in [0, 1]. Returns the 10 logits of the 8-bit network.
export function forwardInt8(qlayers, x) {
  return qlayers.reduce((h, L, i) => {
    const y = linear(L, h);
    return i < qlayers.length - 1 ? y.map((v) => (v < 0 ? 0 : v)) : y;
  }, x);
}

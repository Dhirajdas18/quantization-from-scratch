// Weights rounded to b bits, as q8/fewbits.py: symmetric, q in [-qmax, qmax], qmax = 2^(b-1) - 1,
// scale = max |w| / qmax per layer or per output row, rounding half to even of w * float32(1/s).
// The weights go back as float32 q * s and the network runs in float: weight rounding alone.
import { forward } from "./mlp.js";
import { roundHalfEven } from "./int8.js";

const f = Math.fround;
const EPS = f(2 ** -23);

export function fakeLayers(layers, bits, perChannel) {
  const m = 2 ** (bits - 1) - 1;
  return layers.map(({ W, b, out, inp }) => {
    const big = new Float32Array(perChannel ? out : 1);
    for (let o = 0; o < out; o++) {
      const k = perChannel ? o : 0;
      for (let i = 0, r = o * inp; i < inp; i++) {
        const a = Math.abs(W[r + i]);
        if (a > big[k]) big[k] = a;
      }
    }
    const s = Float32Array.from(big, (c) => Math.max(f(c / m), EPS));
    const inv = Float32Array.from(s, (v) => f(1 / v));
    const Wq = new Float32Array(out * inp);
    for (let o = 0; o < out; o++) {
      const k = perChannel ? o : 0;
      for (let i = 0, r = o * inp; i < inp; i++) {
        const q = Math.min(m, Math.max(-m, roundHalfEven(f(W[r + i] * inv[k]))));
        Wq[r + i] = f(q * s[k]);
      }
    }
    return { W: Wq, b, out, inp, s };
  });
}

// Top class of every 784-pixel picture in px (uint8, pictures back to back).
export function score(layers, px) {
  const n = px.length / 784, top = new Array(n);
  const x = new Float32Array(784);
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < 784; i++) x[i] = px[k * 784 + i] / 255;
    const z = forward(layers, x);
    let best = 0;
    for (let c = 1; c < z.length; c++) if (z[c] > z[best]) best = c;
    top[k] = best;
  }
  return top;
}

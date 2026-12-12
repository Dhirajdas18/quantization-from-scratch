import { forwardInt8, pixelsToInput, quantizeLayers } from "./int8.js";
import { forward, loadWeights, softmax, timePerCall } from "./mlp.js";

const $ = (id) => document.getElementById(id);
let layers = null, grid = null, current = null;
const qlayers = {}; // per scheme, built once from the float weights
const scheme = () => document.querySelector('input[name="scheme"]:checked').value;

const bitsChosen = () => Number(document.querySelector('input[name="bits"]:checked').value);
const scored = {}; // "bits-scheme" -> {acc, accFloat, agree}
let asked = new Set(), worker = null, fbFailed = false;

const mb = (b) => `${(b / 1e6).toFixed(2)} MB`;

function pixels(b64) {
  const bin = atob(b64);
  return Uint8Array.from(bin, (c) => c.charCodeAt(0));
}

function draw(canvas, px) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(28, 28);
  px.forEach((v, i) => {
    const g = 255 - v; // dark clothing on white, as in the README pictures
    img.data.set([g, g, g, 255], 4 * i);
  });
  ctx.putImageData(img, 0, 0);
}

function fillTop(ol, top) {
  ol.replaceChildren(...top.map(({ c, p }) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = grid.classes[c];
    const bar = document.createElement("span");
    bar.className = "bar";
    const fill = document.createElement("span");
    fill.style.transform = `scaleX(${p})`;
    bar.append(fill);
    const pct = document.createElement("span");
    pct.className = "p";
    pct.textContent = `${(100 * p).toFixed(1)}%`;
    li.append(name, bar, pct);
    return li;
  }));
}

function top3(probs) {
  return probs.map((p, c) => ({ c, p })).sort((a, b) => b.p - a.p).slice(0, 3);
}

function pick(k) {
  current = k;
  const it = grid.items[k];
  document.querySelectorAll(".photos button").forEach((b, i) => b.setAttribute("aria-pressed", String(i === k)));
  const px = pixels(it.b64);
  draw($("big"), px);
  const x = pixelsToInput(px);
  qlayers[scheme()] ??= quantizeLayers(layers, scheme() === "channel");
  const f = top3(softmax(forward(layers, x)));
  const q = top3(softmax(forwardInt8(qlayers[scheme()], x)));
  $("timing").textContent = "";
  const ql = qlayers[scheme()];
  // time only after the answer is on screen, and drop the result if another picture was picked
  requestAnimationFrame(() => setTimeout(() => {
    if (current !== k || qlayers[scheme()] !== ql) return;
    const tf = timePerCall(() => forward(layers, x)), tq = timePerCall(() => forwardInt8(ql, x));
    $("timing").textContent = `In your browser one picture takes ${tf.toFixed(2)} ms (float) and ${tq.toFixed(2)} ms (8-bit), in plain JavaScript: no 8-bit hardware path, so this says nothing about PyTorch's speed.`;
  }, 0));
  fillTop($("top-f32"), f);
  fillTop($("top-int8"), q);
  const name = (c) => grid.classes[c];
  $("f-index").textContent = `test picture ${it.index}`;
  $("f-true").textContent = name(it.label);
  const same = f[0].c === q[0].c;
  $("verdict").textContent = same ? `Both answer ${name(f[0].c)}.` : `They disagree: ${name(f[0].c)} against ${name(q[0].c)}.`;
  $("verdict").className = `verdict ${same ? "same" : "differ"}`;
  const right = (c) => (c === it.label ? "right" : "wrong");
  $("readout").textContent = `Test picture ${it.index}, really ${name(it.label)}. Float network: ${name(f[0].c)}, ${(100 * f[0].p).toFixed(1)}%, ${right(f[0].c)}. `
    + `8-bit copy, one scale per ${scheme() === "channel" ? "row" : "layer"}: ${name(q[0].c)}, ${(100 * q[0].p).toFixed(1)}%, ${right(q[0].c)}. ${same ? "They agree." : "They disagree."}`;
}

// Dot and label follow the chosen weight scale: where float and 8-bit differ, one picture at a time.
function markGrid() {
  document.querySelectorAll(".photos button").forEach((b) => {
    const it = grid.items[b.dataset.k];
    const differ = it.disagree[scheme()];
    b.classList.toggle("never", differ);
    b.setAttribute("aria-label", `Test picture ${it.index}, ${grid.classes[it.label]}${differ ? ", the two networks disagree" : ""}`);
  });
}

function buildGrid() {
  const box = $("photos");
  box.replaceChildren(...grid.items.map((it, k) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-pressed", "false");
    b.dataset.k = k;
    const c = document.createElement("canvas");
    c.width = c.height = 28;
    draw(c, pixels(it.b64));
    b.append(c);
    b.addEventListener("click", () => pick(k));
    return b;
  }));
}

async function load() {
  $("retry").hidden = true;
  $("readout").textContent = "Loading the network…";
  try {
    const [g, meta, buf] = await Promise.all([
      fetch("data/grid.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch("weights/mlp-s0.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch("weights/mlp-s0.bin").then((r) => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }),
    ]);
    grid = g;
    layers = loadWeights(buf, meta);
    $("size-f32").textContent = mb(grid.sizes.f32);
    $("size-int8").textContent = mb(grid.sizes.int8);
    buildGrid();
    markGrid();
    pick(current ?? 0);
    startWorker(meta, buf).catch((e) => fbFail(`Could not load the test pictures (${e.message}).`));
  } catch (e) {
    $("readout").textContent = `Could not load the network (${e.message}). Check your connection and try again.`;
    $("retry").hidden = false;
  }
}

// The "fewer bits" panel: scores run in a Worker; each result is kept, so going back is instant.
async function startWorker(meta, buf) {
  const [px, sub] = await Promise.all([
    fetch("data/test1k.bin").then((r) => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }),
    fetch("data/test1k.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
  ]);
  worker?.terminate();
  asked = new Set(); // jobs queued in the old worker died with it
  fbFailed = false;
  worker = new Worker(new URL("./fewbits-worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => { asked.delete(data.key); scored[data.key] = data; showBits(); };
  worker.onerror = () => fbFail("Scoring failed in this browser.");
  worker.postMessage({ type: "init", weights: buf.slice(0), meta, pixels: px, labels: sub.labels });
  showBits();
}

function fbFail(msg) {
  fbFailed = true;
  worker?.terminate();
  worker = null;
  asked = new Set();
  $("bits").removeAttribute("aria-busy");
  $("fb-result").textContent = `${msg} Reload the page to try again.`;
}

function showBits() {
  if (!worker || fbFailed) return;
  const b = bitsChosen(), sc = scheme(), key = `${b}-${sc}`;
  const r = scored[key];
  const box = $("bits");
  if (!r) {
    box.setAttribute("aria-busy", "true");
    $("fb-result").textContent = `Scoring 1,000 pictures with ${b}-bit weights…`;
    if (!asked.has(key)) {
      asked.add(key);
      worker.postMessage({ key, bits: b, perChannel: sc === "channel" });
    }
    return;
  }
  box.removeAttribute("aria-busy");
  const pct = (v) => `${(100 * v).toFixed(1)}%`;
  $("fb-result").textContent = `${b} bits per weight, one scale per ${sc === "channel" ? "row" : "layer"}: `
    + `${pct(r.acc)} right on the first 1,000 test pictures (float network ${pct(r.accFloat)}); `
    + `same answer as the float network on ${pct(r.agree)}.`;
}

$("retry").addEventListener("click", load);
document.querySelectorAll('input[name="bits"]').forEach((r) => r.addEventListener("change", showBits));
document.querySelectorAll('input[name="scheme"]').forEach((r) => r.addEventListener("change", () => {
  if (!layers) return;
  markGrid();
  if (current !== null) pick(current);
  showBits();
}));
load();

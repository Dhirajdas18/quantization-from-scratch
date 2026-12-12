// Scores the 1,000 shipped test pictures with rounded weights, off the page's main thread.
import { loadWeights } from "./mlp.js";
import { fakeLayers, score } from "./fewbits.js";

let layers = null, px = null, labels = null, floatTop = null;

self.onmessage = ({ data }) => {
  if (data.type === "init") {
    layers = loadWeights(data.weights, data.meta);
    px = new Uint8Array(data.pixels);
    labels = data.labels;
    floatTop = score(layers, px);
    return;
  }
  const top = score(fakeLayers(layers, data.bits, data.perChannel), px);
  const n = top.length;
  let right = 0, rightF = 0, same = 0;
  for (let k = 0; k < n; k++) {
    right += top[k] === labels[k];
    rightF += floatTop[k] === labels[k];
    same += top[k] === floatTop[k];
  }
  self.postMessage({ key: data.key, acc: right / n, accFloat: rightF / n, agree: same / n });
};

# Shrinking a network 4× with 8-bit weights, from scratch

A trained network stores each of its weights as a 32-bit float. Store them as 8-bit integers
instead and the file is 4 times smaller. Does the network still give the same answers, and is it
faster? This repo measures that on a Fashion-MNIST classifier: PyTorch does the shrinking, the int8
arithmetic is rebuilt by hand in NumPy and checked against it, and the speed is timed on more than
one machine.

**Live lab:** [dhirajdas18.github.io/quantization-from-scratch](https://dhirajdas18.github.io/quantization-from-scratch/):
pick a clothing picture and see what the full-size network and its 8-bit copy each answer, both computed in your browser, with one weight scale per layer or per row; then round the weights to 6, 4, 3 or 2 bits and score 1,000 test pictures live.

**Result:** the 8-bit copy is 3.98 times smaller (7.46 MB to 1.87 MB) and gives the same
answer as the full network on 99.76% of the 10,000 test pictures (99.69 to 99.83 over 5 seeds).
Test accuracy moves by −0.02 points on average (−0.07 to +0.02). The 8-bit arithmetic, rebuilt by
hand in NumPy, gives PyTorch's outputs bit for bit. The 8-bit copy runs 2.7 times faster than
float32 on an x86 server (Xeon), and 12 times slower on an Apple M6. Rounding only the weights,
4 bits costs 0.1 points with one clipped scale per row, and 2 bits at least 6 points. A float
network of the same file size (393 wide) ties with the 8-bit copy: 8 bits pays only when space is
tighter than the network needs.

## Features

- [x] The full network and its 8-bit copy: file size, test accuracy and agreement over 5 seeds, with PyTorch's `quantize_dynamic`
- [x] 8-bit arithmetic by hand in NumPy, equal to PyTorch bit for bit: one scale per layer and one per output row
- [x] Speed, measured honestly: Apple Silicon and x86, every PyTorch int8 engine, torchao, and NumPy
- [x] Where it breaks: 6, 4, 3 and 2 bits, smaller networks, outlier weights and clipped scales
- [x] The fair test: the 8-bit network against a plain float network of the same file size, and accuracy against size

## Findings

### The setup: a 1.86-million-weight network on Fashion-MNIST

```
28×28 picture → dense 1024 → ReLU → dense 1024 → ReLU → dense 10 → class
```

1,863,690 numbers: 1,861,632 weights and 2,058 biases. Fashion-MNIST has 60,000 training pictures
of clothing in 10 classes; 5,000 of them (500 per class) are held out for validation, and the
network trains on the other 55,000. The 10,000 test pictures are only scored.

Adam (learning rate 0.001), batch 128, cross-entropy, PyTorch's default starting weights, 5 seeds.
The number of epochs was fixed once, before any test score was read: seed 0 trained for 30 epochs,
and its validation loss was lowest after epoch 8 (0.314), so every seed trains for 8.

### 8 bits per weight: 3.98 times smaller, same answers on 99.76% of pictures

Each layer's weights $w$ get one scale $s$, so that the range from $-\max|w|$ to $\max|w|$ is
spread over the 255 steps of a signed byte:

$$s = \frac{\max |w|}{127.5}, \qquad q = \mathrm{round}\!\left(\frac{w}{s}\right) \in [-128, 127], \qquad w \approx s\,q$$

$q$ fits in one byte. These are PyTorch's exact choices, checked on the trained layers: the scale
is $\max|w|/127.5$, zero stays exactly 0, and the weight with the largest size lands on −128 or
just past 127, which is clipped to 127. PyTorch's `quantize_dynamic` does this for every dense layer. At run time
it also rounds each layer's input to 8 bits, multiplies integers, and scales the result back to
float.

![Test accuracy of the float and 8-bit copies of each seed's network](docs/t1_pairs.png)

| 5 seeds: mean, min to max | float32 | int8 |
|---|---|---|
| file size, `torch.save` | 7,457,429 B | 1,874,431 B (3.98× smaller) |
| test accuracy | 88.59% (88.30 to 88.77) | 88.57% (88.30 to 88.79) |
| change, int8 minus float32 | | −0.02 points (−0.07 to +0.02) |
| same top answer on 10,000 test pictures | | 99.76% (99.69 to 99.83) |
| pictures they disagree on | | 23.6 (17 to 31) |

- **Smaller by 3.98, not 4.** The numbers alone need 7,454,760 bytes as float32 and 1,869,876 as
  int8 (1,861,632 one-byte weights, the 2,058 biases kept as 4-byte floats, and 3 scales), which is
  3.99 times. `torch.save` adds a little packaging to each file.
- **Accuracy hardly moves, in either direction.** int8 is lower on 3 seeds, higher on 1 and equal
  on 1. All changes are under a tenth of a point.
- **Where they disagree, neither copy is reliably right.** On seed 0 the two copies split on 18
  pictures, 12 of them shirts, T-shirts, pullovers and coats. The 8-bit copy is right on 10 of
  them and the float one on 8. Over all 5 seeds the float copy is the right one 60 times and the
  8-bit copy 49 times; on the remaining 9 disagreements both are wrong.
- The post that inspired this project reports 7.46 to 1.87 MB, 87.87% to 87.89% accuracy and
  99.71% agreement. Our network has the same shape and the same file sizes; its accuracy is about
  0.7 points higher with this training recipe, which the post does not give.

![The 18 test pictures where seed 0's two copies give different answers](docs/t1_disagree.png)

### 8-bit arithmetic by hand: equal to PyTorch to the last bit

`q8/numpy_int8.py` redoes what PyTorch's int8 layer does, in NumPy, one step at a time. For one
dense layer with input $h$ (a whole batch), weights $W$ and bias $b$:

1. **Weights**, once: $s_w = \max|W| / 127.5$, $q_w = \mathrm{round}(W \cdot \tfrac{1}{s_w})$, clipped to $[-128, 127]$.
2. **Inputs**, for every batch: $lo = \min(0, \min h)$, $hi = \max(0, \max h)$,
   $s_x = (hi - lo)/255$, zero point $z = \mathrm{round}(-lo / s_x)$, and
   $q_x = \mathrm{round}(h \cdot \tfrac{1}{s_x}) + z$, clipped to $[0, 255]$. After a ReLU every input
   is ≥ 0, so $z = 0$.
3. **Integers only:** $\mathrm{acc} = (q_x - z)\, q_w^{\top}$, summed exactly in 32-bit integers.
4. **Back to float:** $\mathrm{out} = \mathrm{acc} \cdot (s_x\, s_w) + b$.

A worked example with 3 weights 0.30, −0.12, 0.05 (so $s_w = 0.30/127.5$, $q_w$ = 127, −51, 21) and
inputs 0.20, 0, 0.75 (so $s_x = 0.75/255$, $q_x$ = 68, 0, 255):
acc = 68·127 + 0·(−51) + 255·21 = 13,991, and 13,991 · $s_x s_w$ = 0.0968. The float answer is 0.0975.

Rounding is half to even, and PyTorch multiplies by $1/s$ instead of dividing by $s$. Both
details matter: dividing, or rounding halves up, changes a few of the 8-bit values, and the outputs
stop matching. With them, the NumPy logits equal PyTorch's **bit for bit** on all 10,000 test
pictures, for all 5 seeds and both scale choices below.

![Test pictures whose answer changes, for each rounding alone and together](docs/t2_split.png)

| 5 seeds: mean, min to max | one scale per layer | one scale per row |
|---|---|---|
| weight error ‖W − s·q‖ / ‖W‖, layers 1, 2, 3 | 2.6%, 2.4%, 2.7% | 0.97%, 1.2%, 1.6% |
| weights rounded to exactly 0 | 4.0 to 4.9% per layer | 1.4 to 2.7% per layer |
| test accuracy | 88.57% (88.30 to 88.79) | 88.60% (88.29 to 88.81) |
| same answer as the float network | 99.76% (99.69 to 99.83) | 99.83% (99.73 to 99.90) |
| the same, one picture at a time | 99.80% (99.76 to 99.87) | 99.87% (99.76 to 99.94) |
| raw size | 1,869,876 B | 1,878,096 B |

- **Rounding the weights changes more answers than rounding the inputs.** With only the weights
  rounded, 19.4 pictures in 10,000 change answer (12 to 25); with only the inputs, 9.6 (7 to 15);
  with both, 23.6, fewer than the two added up.
- **One scale per row helps, a little.** Each of the 1,024 rows gets its own scale, so a row of
  small weights is no longer rounded on a grid sized for the biggest weight in the layer. Weight
  error falls by 40 to 63% per layer, and changed answers fall from 23.6 to 16.8 (equal on seed 0, fewer on the
  other 4). It costs 2,058 scales instead of 3: 8 kB, the file is 3.97 times smaller instead of 3.99.
- **The same picture can get a different answer depending on its batch.** The input scale comes from
  the largest value in the whole batch, so a picture scored alone is rounded on a different grid
  than inside a batch of 10,000. 12.8 pictures (10 to 14) change answer between the two. The lab
  scores one picture at a time.

### Speed: 2.7 times faster on an x86 server, 12 times slower on this Mac

The same seed-0 network, timed on one CPU thread: 5 warm-up calls, then the median of 50 calls
(1,000 for single pictures), in two passes with the order reversed; the slower pass counts. Two
machines: this Mac (Apple M6) and a GitHub Actions Linux runner (Intel Xeon 6975P-C, a shared cloud
machine, so its numbers are noisier). Same PyTorch (2.15), same weights.

![Time per 1,000 pictures for every path on both machines](docs/t3_speed.png)

| ms per 1,000 pictures, batches of 1,000 | Apple M6 | Xeon 6975P-C |
|---|---|---|
| PyTorch float32 | **2.5** | 19.7 |
| PyTorch int8 (`quantize_dynamic`), qnnpack | 30.5 (12× slower) | 89.6 (4.5× slower) |
| PyTorch int8, x86 / fbgemm engine | not available | **7.3 (2.7× faster)** |
| PyTorch int8, oneDNN engine | not available | **3.4 (5.9× faster)** |
| torchao int8 (weights and inputs) | 22.0 (8.7× slower) | 10.5 (1.9× faster) |
| torchao int8, weights only | 2.8 (1.1× slower) | 20.7 (1.05× slower) |
| NumPy float32 | 3.1 | 21.2 |
| NumPy int8, by hand | 507 | 843 |

| ms per 1,000 pictures, one picture at a time | Apple M6 | Xeon 6975P-C |
|---|---|---|
| PyTorch float32 | **22.8** | 302 |
| PyTorch int8, qnnpack | 271 | 434 |
| PyTorch int8, x86 / fbgemm | not available | **86 (3.5× faster)** |

- **The post's speed-up is real on x86.** It reports 34.6 to 11.1 ms (3.1×); the x86 and fbgemm
  engines here give 19.7 to 7.3 ms (2.7×) on batches of 1,000 and 3.5× one picture at a time. Their
  agreement with the float network, 99.71%, is the post's figure exactly; qnnpack's is 99.82%.
  fbgemm rounds each layer's input to 7 bits by default (`reduce_range`), qnnpack ignores that
  setting, so they round differently.
- **On this Mac every 8-bit path is slower.** PyTorch's int8 takes 12 times as long as float32 and
  torchao's 8.7 times. Only "weights only" comes close (2.8 against 2.5 ms): it stores int8 but turns
  the weights back into floats for the multiplication. The Mac's float32 is also 7.8 times faster
  than the Xeon's. Why the int8 kernels are so slow here, I haven't tested.
- **The engine matters more than the number of bits.** On the same Xeon, PyTorch's int8 runs at 3.4,
  7.3 or 89.6 ms depending on the engine: oneDNN, x86/fbgemm or qnnpack (built for phones).
- **Integer maths in NumPy is slow.** NumPy sends float matrix products to an optimised library
  (Accelerate on the Mac, OpenBLAS on Linux) but multiplies integers with its own plain loops, so the
  hand-written int8 network is 160 times slower than NumPy float32 on the Mac. It is there to be
  checked, not to be fast.
- With all 12 threads instead of one, a single cold call of PyTorch int8 (qnnpack) on the Mac took
  8.1 ms against 2.7 ms for float32: still slower.

### Where it breaks: 4 bits is fine with a clipped scale, 2 bits is not

Here only the weights are rounded, to b bits, and the network then runs in float: this measures
the weight rounding alone. The grid is symmetric with 2<sup>b</sup> − 1 levels (2 bits: −s, 0, +s),
rounding half to even, and equals PyTorch's `fake_quantize_per_tensor_affine` /
`fake_quantize_per_channel_affine` bit for bit. The scale s comes from the largest weight, or from
a **clipped** value: a percentile of |w|, with weights beyond it pinned to the top level. The
percentile was chosen on the 5,000 validation pictures only (seed 0, 1024-wide net, from 100 down
to 90), once per bit width and scheme, then fixed for every network and seed.

![Test accuracy against bits for the 1024-wide network](docs/t4_bits.png)

| bits | one scale per layer, max \|w\| | per layer, clipped | one scale per row, max \|w\| | per row, clipped | percentile chosen (layer / row) |
|---|---|---|---|---|---|
| 8 | 88.6 (+0.0) | 88.6 (+0.0) | 88.6 (+0.0) | 88.6 (+0.0) | 100 / 100 |
| 6 | 88.6 (+0.0) | 88.5 (−0.1) | 88.6 (−0.0) | 88.5 (−0.1) | 99.9 / 99 |
| 4 | 85.1 (−3.5) | 88.2 (−0.4) | 86.6 (−2.0) | **88.5 (−0.1)** | 99.9 / 99.5 |
| 3 | 42.4 (−46.2) | 87.4 (−1.2) | 76.0 (−12.6) | **87.9 (−0.7)** | 98 / 95 |
| 2 | 10.0 (−78.6) | **82.5 (−6.0)** | 18.9 (−69.7) | 73.3 (−15.3) | 90 / 90 |

Test accuracy (%) of the 1024-wide network, mean of 5 seeds (change from float32 in points);
float32 is 88.6%.

- **Down to 6 bits nothing happens.** Every scheme stays within 0.1 points of float.
- **The largest weights decide when it breaks.** In each layer the biggest weight is 2.2 to 2.5
  times the 99.9th percentile of |w|. With the scale set by that one weight, most weights round to
  zero: at 4 bits, one scale per layer, 70 to 79% of each layer's weights become 0; at 2 bits,
  99.9%, and the network answers at chance (10%). Clipping the scale gives up those few weights to
  keep the rest: at 3 bits it turns −46.2 points into −1.2.
- **One scale per row helps most when the scale is not clipped** (4 bits: −3.5 to −2.0; 3 bits:
  −46.2 to −12.6). With a clipped scale it is the best scheme at 4 and 3 bits, but at 2 bits one
  scale per layer does better (−6.0 against −15.3); I haven't tested why. Both 2-bit choices sit on
  the edge of the percentile grid (90), where validation accuracy was still rising, so a lower
  percentile might do better; the grid was not widened after the test scores were seen.

![Change in accuracy against bits for four network widths](docs/t4_widths.png)

| change in points, clipped scale | 784-32-32-10 | 784-128-128-10 | 784-512-512-10 | 784-1024-1024-10 |
|---|---|---|---|---|
| float32 accuracy | 87.3% | 88.6% | 88.6% | 88.6% |
| 4 bits, per layer / per row | −8.4 / −4.0 | −0.6 / −0.3 | −0.3 / −0.2 | −0.4 / −0.1 |
| 3 bits, per layer / per row | −14.3 / −7.4 | −2.5 / −1.2 | −1.0 / −0.7 | −1.2 / −0.7 |
| 2 bits, per layer / per row | −39.9 / −43.5 | −12.1 / −17.8 | −8.4 / −16.4 | −6.0 / −15.3 |

- **Small networks break first.** The 32-wide network (26,432 weights) loses 8.4 points at 4 bits
  where the wider ones lose under 1. Each network was trained with the same recipe, for the epoch
  count its own seed-0 validation loss picked (32: 30, the cap, still improving; 128: 15; 512: 9;
  1024: 8). Above 128 wide, extra width buys little more tolerance.
- This is weight rounding only. The 8-bit copy above also rounds each layer's input, which changes
  more answers: at 8 bits, 23.6 per 10,000 against 19.4 for its weights alone.

### The fair test: a smaller float network of the same file size ties

Shrinking a big network to 8 bits should be compared with simply training a smaller float network
that takes the same space. The widest float network no bigger on disk (`torch.save`) than the 8-bit
1024-wide copy (1,874,431 bytes) is 784-393-393-10 (1,871,957 bytes). It was trained with the same
recipe, for the 13 epochs its own seed-0 validation loss picked.

| test accuracy, 5 seeds | mean | min to max |
|---|---|---|
| 1024 wide, 8-bit copy, one scale per layer (the post's method) | 88.57% | 88.30 to 88.79 |
| 1024 wide, 8-bit copy, one scale per row | 88.60% | 88.29 to 88.81 |
| 393 wide, float32, same file size | 88.75% | 88.02 to 89.13 |

The ranges overlap and the 8-bit copy scores higher on 1 seed of 5, so neither wins. For this task
the 1024-wide network is far bigger than it needs to be.

![Test accuracy against raw size for every width at float32, int8 and int4](docs/t5_curve.png)

Raw size here counts only the numbers: packed weights plus float32 biases and scales. The int4
points round the weights only (one clipped scale per row, the 4-bit percentile chosen on validation
in the previous section), since PyTorch has no 4-bit kernel to run them.

| width | float32 | int8 (PyTorch) | int4 (weights only) |
|---|---|---|---|
| 32 | 87.31% at 106 kB | 87.24% at 27 kB | 83.30% at 14 kB |
| 128 | 88.56% at 473 kB | 88.54% at 119 kB | 88.24% at 61 kB |
| 393 | 88.75% at 1.87 MB | 88.79% at 470 kB | 88.61% at 240 kB |
| 512 | 88.57% at 2.68 MB | 88.57% at 673 kB | 88.33% at 343 kB |
| 1024 | 88.59% at 7.45 MB | 88.57% at 1.87 MB | 88.48% at 947 kB |

- **From 128 wide up, accuracy stops rising:** float32 and int8 stay between 88.5 and 88.8% at
  every width. Past that point extra width only adds bytes.
- **Shrinking pays when space is tight.** At about 110 kB the float choice is the 32-wide network
  (87.31%); the 128-wide network in 8 bits takes 119 kB and scores 88.54%, 1.2 points more. The
  128-wide network in 4 bits beats the 32-wide float network at 61 kB, under 60% of its size.
- **4 bits costs a little more than 8:** 0.1 to 0.3 points from 128 wide up, 4 points at 32 wide.

### When shrinking pays

| Question | Answer on this network | Section |
|---|---|---|
| Does the 8-bit copy keep the answers? | Same answer on 99.76% of test pictures; accuracy −0.02 points | 8 bits per weight |
| How much smaller? | 3.98 times on disk (7.46 to 1.87 MB) | 8 bits per weight |
| Is it faster? | Depends on the engine: 2.7 to 5.9 times faster on an x86 server, 12 times slower on an Apple M6 | Speed |
| How few bits for the weights? | 6 bits cost nothing; 4 bits −0.1 and 3 bits −0.7 points with one clipped scale per row; 2 bits at least −6 | Where it breaks |
| What breaks it first? | A scale set by the largest weight (2.2 to 2.5 times the 99.9th percentile), and small networks | Where it breaks |
| Better than a smaller float network? | Not at the post's size (a tie); yes when space is tight (+1.2 points at about 110 kB) | The fair test |

Shrink a network to 8 bits when the size limit is below what the task needs in float and the
machine it runs on has fast int8 kernels (x86 servers here; check yours, since PyTorch's ARM
kernels were slower than float on this Mac). Below 8 bits, clip the scale and use one per row.
Before shrinking, train a smaller float network that fits the same space: here it scored the same.

## Quick start

```bash
uv sync
uv run pytest -q          # includes the JavaScript tests when Node is installed
uv run q8 report 1        # trains 5 networks if not cached (about 11 s each), rebuilds docs/
uv run q8 report 2        # the NumPy rebuild against PyTorch, about 2 minutes
uv run q8 bench --out docs/data/t3_mac.json   # time every path here, about 2 minutes
uv run q8 report 3        # merge with docs/data/t3_linux.json (from the "Speed benchmark" workflow)
uv run q8 report 4        # bits, widths, clipping; trains 15 smaller networks if not cached
uv run q8 report 5        # the same-size float rival (393 wide) and the size curve
```

```python
from q8 import data, quant, train

X, y = data.splits()["test"]
net, _ = train.get(0)                       # seed 0: cached in runs/, or trained
q = quant.quantize(net)                     # PyTorch's dynamic int8 copy (qnnpack engine)
quant.agreement(quant.predict(net, X), quant.predict(q, X))
quant.state_bytes(net), quant.state_bytes(q)
```

## Design

| Module | What it does |
|---|---|
| `q8/data.py` | Fashion-MNIST from the official files, pinned by SHA-256; train/validation/test split |
| `q8/models.py` | The network: 784 → 1024 → 1024 → 10, ReLU |
| `q8/train.py` | Adam on CPU, the fixed epoch rule, weights cached per settings and seed in `runs/` |
| `q8/quant.py` | The 8-bit copy with `quantize_dynamic` (one scale per layer or per row), file sizes, predictions and agreement |
| `q8/numpy_int8.py` | The same 8-bit arithmetic by hand in NumPy, equal to PyTorch bit for bit |
| `q8/fewbits.py` | Rounds only the weights to 2 to 8 bits (max or clipped scale, per layer or per row), equal to PyTorch's fake quantisation |
| `q8/bench.py` | Times float32 against every 8-bit path on one thread and records the machine |
| `q8/report.py`, `q8/cli.py` | `q8 report <topic>`: charts and the numbers behind them in `docs/` |
| `site/mlp.js`, `site/int8.js`, `site/fewbits.js` | The float network, its 8-bit arithmetic and the fewer-bits rounding in JavaScript for the live lab, tested against NumPy through Node (the rounding bit for bit) |

- **Test pictures are only scored.** The epoch count came from validation loss; nothing is tuned on
  the test set.
- **No lucky seed.** Every number is over 5 seeds, with the range; the lab and charts show seed 0.
- PyTorch 2.15 marks `torch.ao.quantization` as deprecated in favour of
  [torchao](https://github.com/pytorch/ao). The old call is used here because it is what the post
  measured; torchao 0.18 is compared in the speed section.
- On Apple Silicon the only int8 engine PyTorch ships is qnnpack, so `quant.py` selects it.
- Idea from a Neuron post ("Shrink a model 4x and keep it smart"). Code and numbers here are our own.

MIT licence.

# Shrinking a network 4× with 8-bit weights, from scratch

A trained network stores each of its weights as a 32-bit float. Store them as 8-bit integers
instead and the file is 4 times smaller. Does the network still give the same answers, and is it
faster? This repo measures that on a Fashion-MNIST classifier: PyTorch does the shrinking, the int8
arithmetic is rebuilt by hand in NumPy and checked against it, and the speed is timed on more than
one machine.

**Live lab:** [dhirajdas18.github.io/quantization-from-scratch](https://dhirajdas18.github.io/quantization-from-scratch/):
pick a clothing picture and see what the full-size network and its 8-bit copy each answer.

**Result so far:** the 8-bit copy is 3.98 times smaller (7.46 MB to 1.87 MB) and gives the same
answer as the full network on 99.76% of the 10,000 test pictures (99.69 to 99.83 over 5 seeds).
Test accuracy moves by −0.02 points on average (−0.07 to +0.02).

## Features

- [x] The full network and its 8-bit copy: file size, test accuracy and agreement over 5 seeds, with PyTorch's `quantize_dynamic`
- [ ] 8-bit arithmetic by hand in NumPy, checked against PyTorch: one scale per layer and one per output row
- [ ] Speed, measured honestly: Apple Silicon and x86, PyTorch's two int8 paths and NumPy
- [ ] Where it breaks: 6, 4, 3 and 2 bits, smaller networks, outlier weights
- [ ] The fair test: the 8-bit network against a plain float network of the same file size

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

## Quick start

```bash
uv sync
uv run pytest -q          # includes the JavaScript tests when Node is installed
uv run q8 report 1        # trains 5 networks if not cached (about 11 s each), rebuilds docs/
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
| `q8/quant.py` | The 8-bit copy with `quantize_dynamic`, file sizes, predictions and agreement |
| `q8/report.py`, `q8/cli.py` | `q8 report <topic>`: charts and the numbers behind them in `docs/` |
| `site/mlp.js` | The float network in JavaScript for the live lab, tested against NumPy through Node |

- **Test pictures are only scored.** The epoch count came from validation loss; nothing is tuned on
  the test set.
- **No lucky seed.** Every number is over 5 seeds, with the range; the lab and charts show seed 0.
- PyTorch 2.15 marks `torch.ao.quantization` as deprecated in favour of
  [torchao](https://github.com/pytorch/ao). The old call is used here because it is what the post
  measured; torchao is compared in the speed section.
- On Apple Silicon the only int8 engine PyTorch ships is qnnpack, so `quant.py` selects it.
- Idea from a Neuron post ("Shrink a model 4x and keep it smart"). Code and numbers here are our own.

MIT licence.

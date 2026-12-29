title: Neural rendering
description: A small network repaints the pictures so that they look more like those of a real camera. Labels still fit.

```python notest
import streetloom

env = streetloom.make(neural="natural", device="cuda")
obs = env.reset(seed=0)
obs["neural"]                           # shape and type of obs["rgb"], which stays as it was
```

![The same moment as on the first page, repainted by "natural".](neural.webp)

The network changes colours and surfaces, not where things are. Depth, classes and boxes therefore still belong to the repainted picture.

## Networks

| Name | Look |
|---|---|
| `natural` | calm colours close to those of a modern camera; the best place to start |
| `cityscapes` | the greenish, flat look of the Cityscapes dataset |
| `vistas` | strong colours, like phone and dashcam pictures; bright lines can bleed |

Weights are downloaded the first time, 25 MB each: `streetloom download natural`. They come from [HyPER-GAN](https://github.com/stefanos50/HyPER-GAN) by Stefanos Pasios and Nikos Nikolaidis, under the MIT licence.

## Settings

```python notest
env = streetloom.make(neural=dict(weights="natural", amount=.7, steady=.8), outputs=("rgb", "flow"), device="cuda")
```

| Setting | Default | Meaning |
|---|---|---|
| `weights` | | a name, a file, or a function |
| `amount` | 1 | less than 1 mixes the original in |
| `steady` | 0 | up to 1: carries what was painted along with the motion of the picture, which calms flickering. Needs the output `flow` |
| `half` | `True` | half precision on the GPU, twice as fast |

## Flicker

Each picture is painted on its own, so fine detail may change from one to the next. We measured how much neighbouring pictures differ after their motion is taken out, in grey levels of 255. Lower is calmer.

| Scene | Original | Repainted | With `steady=.8` |
|---|---|---|---|
| Street by day | 3.81 | 4.61 | 3.58 |
| Second street | 3.19 | 4.03 | 3.07 |
| Open road | 1.93 | 2.33 | 1.91 |
| Rain at night | 3.83 | 3.58 | 3.05 |

`steady` costs about 3 ms for a picture of 1280 x 720 on an RTX 4060 Laptop, where painting takes about 23 ms.

## Your own network

Anything that turns pictures into pictures fits. It gets a batch `(n, 3, height, width)` in [-1, 1] and returns the same.

```python notest
import torch
from streetloom import plugins

@plugins.network("grey")
def grey(x):
    return x.mean(1, keepdim=True).expand_as(x)

env = streetloom.make(neural="grey")
```

Files that you train with HyPER-GAN work as they are: `neural="mine.pth"`. Files are read with PyTorch's `weights_only`, so they cannot run code. Networks in [ONNX, TensorRT or OpenVINO](model-formats) fit as well: `neural="mine.onnx"`.

For large generative models, see [Control signals](control-signals): record what they need and run them afterwards.

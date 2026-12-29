title: ONNX, TensorRT and OpenVINO
description: Run networks in the format in which you ship them, on what the simulator sees, and write your own in the same formats.

| Ending | Runs with | Package | Hardware |
|---|---|---|---|
| `.onnx` | ONNX Runtime | `onnxruntime-gpu` or `onnxruntime` | NVIDIA GPU, any processor |
| `.engine` | TensorRT | `tensorrt` | the type of NVIDIA GPU it was made on |
| `.xml` | OpenVINO | `openvino` | processors, graphics and NPUs of Intel |
| `.ts` | TorchScript | `torch` | whatever PyTorch supports |
| `.pt2` | `torch.export` | `torch` | whatever PyTorch supports |

You only need the packages of the formats that you use.

## Run a network

```python notest
import streetloom
from streetloom import models

net = models.load("detector.onnx")
env = streetloom.make(cameras="front", width=640, height=640, device="cuda")
obs = env.reset(seed=0)

answer = net(models.pictures(obs["rgb"][:, 0]))      # tensors in, tensors out, on the same device
```

`models.pictures` turns pictures into `(n, 3, height, width)` between 0 and 1. It also takes the `mean` and `std` that your network was trained with. `net.device` tells where the network really runs.

::: warning
Files ending in `.engine`, `.ts` and `.pt2` can contain code. Load them only from people you trust.
:::

## Write a network

Writing `.onnx`, `.engine` and `.xml` also needs the package `onnx`.

::: tabs
== ONNX
```python notest
models.export(my_network, "mine.onnx", (1, 3, 640, 640))
```
== TensorRT
```python notest
models.export(my_network, "mine.engine", (1, 3, 640, 640), half=True)
```
== OpenVINO
```python notest
models.export(my_network, "mine.xml", (1, 3, 640, 640))
```
== From a file
```python notest
models.export("mine.onnx", "mine.engine", (1, 3, 640, 640))
```
:::

| Argument | Meaning |
|---|---|
| `example` | a tensor, or the shape of one |
| `half` | 16 bit numbers: faster on a GPU, and a smaller file |
| `dynamic` | any number of pictures at a time, and not only that of the example |
| `outputs` | names for the outputs |

TensorRT builds an engine for the GPU in your machine. For a network of 25 MB this took 20 to 40 seconds.

## Use it for neural rendering

A network that repaints pictures goes straight into the simulator:

```python notest
env = streetloom.make(neural="natural.engine", device="cuda")
```

The [built-in networks](neural-rendering) can be written from the command line. The pictures of the simulator must then have the same size:

```bash
streetloom export natural natural.engine --size 1280x720 --half
```

## Speed

The network `natural` on one picture of 1280 x 720, on an RTX 4060 Laptop. OpenVINO ran on the processor, a Core i7-13650HX.

| Runs with | 32 bit | 16 bit |
|---|---|---|
| TensorRT 11.5 | 28 ms | 11 ms |
| ONNX Runtime 1.23 | 84 ms | 15 ms |
| PyTorch 2.7 | 88 ms | 21 ms |
| OpenVINO 2026.5 | not measured | 413 ms |

All results match PyTorch at 32 bit within 5 of 255 grey levels, and within 0.05 on average.

## If ONNX Runtime uses the processor

`onnxruntime-gpu` must fit your version of CUDA. Version 1.23 is for CUDA 12, version 1.32 needs CUDA 13. If it does not fit, the network still runs, but on the processor, and Streetloom warns.

```bash
pip install "onnxruntime-gpu==1.23.2"         # with PyTorch for CUDA 12
```

title: Colab, Kaggle and servers
description: Streetloom renders natively on machines without a screen. Measured on the free GPUs of Colab and Kaggle.

There is no virtual display, no Xvfb and no container to set up. The same build as on a desktop renders on the GPU of the notebook.

::: tabs
== Colab

Choose Runtime, Change runtime type, T4 GPU. Then:

```python notest
!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
!git clone --depth 1 https://github.com/anhduckkzz/streetloom
!cd streetloom && ~/.cargo/bin/cargo build --release --locked && pip install -q ".[video]"
!streetloom download city
!streetloom doctor

import streetloom
from PIL import Image
env = streetloom.make(map="region", cameras="front", device="cpu")
Image.fromarray(env.reset(seed=1)["rgb"][0, 0])
```

== Kaggle

In the settings of the notebook choose GPU T4 x2 as accelerator and switch Internet on. Then:

```python notest
!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
!git clone --depth 1 https://github.com/anhduckkzz/streetloom
!cd streetloom && ~/.cargo/bin/cargo build --release --locked && pip install -q ".[video]"
!streetloom download city
!streetloom doctor

import streetloom
from PIL import Image
env = streetloom.make(map="region", cameras="front", device="cpu")
Image.fromarray(env.reset(seed=1)["rgb"][0, 0])
```

== Linux server

```bash
git clone https://github.com/anhduckkzz/streetloom
cd streetloom
cargo build --release --locked
pip install .
streetloom download city
streetloom doctor
```

An NVIDIA driver is enough. If the Vulkan loader is not installed, Streetloom loads the driver itself.

== Docker

The driver has to offer graphics to the container, which NVIDIA's runtime does only when asked:

```bash
docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -it python:3.12 bash
```

Then install as on a server. Mount a folder at `/root/.cache/streetloom` to keep the city between containers. This recipe follows NVIDIA's documentation and has not been tried by us yet.
:::

## Measured speeds

Milliseconds for one step, simulation of 60 vehicles and 60 people and all four standard outputs included, and the video memory of the process. The RTX 4060 was measured with the current version, the two T4 with version 0.2.0, whose light was simpler; expect the current one to be slower there, or use `quality="light"`.

| | RTX 4060 Laptop | Colab T4 | Kaggle T4 |
|---|---|---|---|
| 1 camera, 1280 x 720 | 13.6 ms, 634 MiB | 15.3 ms, 419 MiB | 15.3 ms, 419 MiB |
| 6 cameras, 1280 x 720 | 69.4 ms, 773 MiB | 51.0 ms, 536 MiB | 50.1 ms, 536 MiB |
| the same with `quality="light"` | 42.4 ms, 710 MiB | | |
| 6 cameras, copied to numpy | 73.6 ms, 611 MiB | 54.7 ms, 536 MiB | 54.7 ms, 536 MiB |
| 6 cameras and a LiDAR | 71.2 ms, 775 MiB | 63.0 ms, 564 MiB | 62.6 ms, 564 MiB |
| 16 worlds, 320 x 180 | 28.7 ms, 654 MiB | 25.6 ms, 446 MiB | 24.4 ms, 446 MiB |
| 64 worlds, 128 x 72, no shadows | 26.6 ms, 494 MiB | 44.1 ms, 341 MiB | 32.4 ms, 341 MiB |
| 256 worlds, vectors only | 11.0 ms | 54.2 ms | 40.9 ms |
| all sensors of nuScenes, to numpy | 117.5 ms, 712 MiB | 111.9 ms, 628 MiB | 109.3 ms, 628 MiB |
| voxels and a camera of 640 x 360 | 8.0 ms, 555 MiB | 7.3 ms, 418 MiB | 7.2 ms, 418 MiB |
| 1 camera with neural rendering | 35.2 ms, 1014 MiB | 57 ms, 418 MiB | 56.9 ms, 418 MiB |

Each number of the RTX 4060 is the middle of five runs of 20 steps, which differed by up to a tenth. The memory includes that of CUDA.

The notebooks have 2 (Colab) and 4 (Kaggle) processor cores, which is why many worlds without pictures take longer there. The memory of PyTorch comes on top: the last row counts it on Windows only.

Colab ran driver 580.82, Python 3.13 and glibc 2.39; Kaggle ran Ubuntu 24.04 and Python 3.13. The test suite was run on Colab as well.

## Tips for notebooks

- The city is downloaded again in every new session, which takes about half a minute. To keep it, set `STREETLOOM_HOME` to a folder on Google Drive, or add it as a Kaggle dataset and set `STREETLOOM_PACK`.
- Kaggle has two T4. The simulator draws on the card that PyTorch uses at the moment, so one process for each card works as usual, with `torch.cuda.set_device` or `CUDA_VISIBLE_DEVICES`. `device="cuda:1"` names a card, and leaves the first free for training.
- A closed environment frees its video memory at once. In notebooks call `env.close()` before you make the next one.
- Show a video with `streetloom render drive.mp4` and `IPython.display.Video("drive.mp4", embed=True)`.

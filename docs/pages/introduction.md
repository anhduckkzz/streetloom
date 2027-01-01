title: Introduction
description: Streetloom is a driving simulator whose main user is a program: a policy that learns, a pipeline that collects data, or an AI assistant that asks what happens next.

A simulator is usually an application that a person opens, and that programs may also talk to. Streetloom is built the other way round. It is a Python package. You install it, call `make`, and get pictures, labels and vectors back, on a laptop, in a notebook or on a server without a screen. A window for people exists too, and is there for trying out maps.

```python
import streetloom

env = streetloom.make(map="region", cameras="front", weather="rain", device="cpu")
obs = env.reset(seed=7)
obs, reward, terminated, truncated, info = env.step([[0.4, 0.0]])   # throttle and steering
obs["rgb"].shape                                                     # (1, 1, 720, 1280, 3)
```

![One moment in the region map, as the simulated camera sees it.](rgb.webp)

## Ways to connect

The same simulator, with the same names for maps, weather and scenarios, can be reached in many ways. None of them is a side door: a person at a keyboard is one more user.

::: cards
- [Python](python) `make`, `reset`, `step`. Tensors stay on the GPU. The full interface.
- [Agents and function calling](agents) Every ability as a function with a schema, for language models and planners: from "turn left" down to the pedals.
- [MCP](mcp) The same functions for AI assistants: start a world, drive, look, place a child behind a van, write a dataset.
- [HTTP API](http-api) The same functions for any language, described by OpenAPI.
- [Command line](cli) Pictures, videos and datasets without writing code.
- [Configuration files](configuration) A whole run in one TOML file that you can keep and compare.
- [Remote](remote) The GPU in one machine, your program in another.
- [Plugins](plugins) Your own scenarios, rewards, sensors and networks, by name, in all of the above.
:::

## What it gives you

| | |
|---|---|
| Pictures | colour, depth, classes, instances, normals, optical flow, events, 2D and 3D boxes |
| Range sensors | LiDAR and radar with real beam layouts, echoes, ghosts, rain and motion distortion |
| Space | voxel grids with classes and instances, lane maps, a view from above |
| Known cars | the sensors of nuPlan, Argoverse 2, Waymo, nuScenes, KITTI-360, PandaSet and others, by name |
| World | OpenDRIVE and OpenStreetMap roads, traffic, people, ten kinds of weather, 18 dangerous situations |
| Datasets | COCO, YOLO, KITTI, nuScenes, Cityscapes, BDD100K, CULane and [many more](labels), video, and questions with answers for vision-language models |
| Maps | the [HD map](hd-maps) as data, as Lanelet2, OpenDRIVE or GeoJSON, and as a surveyed point cloud |
| Standards | [OpenDRIVE, OpenSCENARIO, OpenLABEL, OSI](standards) |
| Networks | datasets for PyTorch, and networks in ONNX, TensorRT, OpenVINO and TorchScript |
| Agents | [tasks with a goal and a score](tasks), events that name who was hit, lights and traffic that obey calls |
| Tests | a moment continued in several ways, and a search for the situations in which your driver crashes |

## What it is careful about

**Memory.** Six cameras of 1280 x 720 in a city with 1.5 GB of assets take about 0.7 to 0.9 GB of video memory, so your network has the rest of the card.

**Repeatability.** The same seed and the same actions give the same drive, and the same pictures bit for bit on the same machine.

**Honesty.** [Limits](limits) lists what is simplified or missing. Read it before you rely on a result.

## Where to go next

::: cards
- [Installation](installation) One command, on Windows and Linux.
- [Quickstart](quickstart) From nothing to a picture, a policy and a dataset.
- [Concepts](concepts) Worlds, steps, observations and names: ten minutes that save hours.
- [Perception models](models) Train and test detectors, segmentation and depth networks.
- [Colab and Kaggle](platforms) Rendering on free cloud GPUs, with measured speeds.
:::

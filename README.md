<div align="center">

<img src="docs/images/mark.svg" width="96" alt="Three slanted bars, the logo of Streetloom">

# Streetloom

**A whole city on one graphics card.**<br>
An open-source driving simulator that programs operate: policies, planners, pipelines and AI agents.

[**Website**](https://anhduckkzz.github.io/streetloom/) &nbsp;|&nbsp; [**Documentation**](https://anhduckkzz.github.io/streetloom/docs/introduction.html) &nbsp;|&nbsp; [**Quickstart**](https://anhduckkzz.github.io/streetloom/docs/quickstart.html) &nbsp;|&nbsp; [**Download**](https://github.com/anhduckkzz/streetloom/releases/latest)

</div>

![One drive in clear weather, at dusk, in rain and in night rain, side by side](docs/images/weather.webp)

<p align="center"><i>One drive, repeated exactly. Only the weather changes. Rendered live with the default settings.</i></p>

Streetloom is a Python package with an engine in Rust and Vulkan. You call `make`, `reset` and `step`, and get camera pictures, LiDAR, radar, labels and vectors, already on the GPU. It is built for programs: policies that learn, pipelines that collect data, AI agents that act. Everything it can do is a function with a schema, in Python, over MCP and over HTTP.

## What comes out

![One moment as colour, distance, classes, boxes, motion and surface directions](docs/images/layers.webp)

| | |
|---|---|
| **Pictures** | colour, depth, classes, instances, normals, optical flow, events, 2D and 3D boxes, for any number of cameras, fisheyes and rolling shutters included; `look="dashcam"` and seven others set a whole camera by name |
| **Range sensors** | [LiDAR and radar](https://anhduckkzz.github.io/streetloom/docs/lidar-radar.html) with real beam layouts, several echoes, ghosts, rain and motion distortion |
| **Motion** | [inertial unit, satellite receiver and wheel speeds](https://anhduckkzz.github.io/streetloom/docs/vehicle-sensors.html), with the drift, noise and gaps of real ones |
| **Space** | voxel grids with classes and instances, lane maps, a view from above |
| **Known cars** | the sensor sets of nuPlan, Argoverse 2, Waymo, nuScenes, KITTI-360, PandaSet and others: `make(rig="nuscenes")` |
| **Labels** | [some thirty formats](https://anhduckkzz.github.io/streetloom/docs/labels.html), such as COCO, YOLO, KITTI, nuScenes, Cityscapes, BDD100K and CULane; video, and questions with answers for vision-language models |
| **Maps** | [lanes, topology, paint, lights and signs as data](https://anhduckkzz.github.io/streetloom/docs/hd-maps.html), as Lanelet2, OpenDRIVE and GeoJSON, and as a point cloud |
| **Standards** | [OpenSCENARIO in and out, OpenLABEL, OSI](https://anhduckkzz.github.io/streetloom/docs/standards.html) |

The picture comes in three qualities with the same labels: `fast` is the default, `light` takes about 40 % less time, `photo` follows light over several surfaces. The car you drive stands on four springs, and its wheels turn, lock and spin [on their own](https://anhduckkzz.github.io/streetloom/docs/driving.html#tyres).

## Install

Streetloom is not on PyPI yet, so build it once from source. You need [Rust](https://rustup.rs); the shaders are compiled already.

```sh
git clone https://github.com/anhduckkzz/streetloom
cd streetloom
cargo build --release --locked
pip install .
streetloom download city        # 1.55 GB, once
streetloom doctor               # says what is missing, if anything
```

It runs on 64-bit Windows and Linux, with or without a screen, with Python 3.8 or newer and an NVIDIA GPU with mesh shaders (Turing or newer). Tried on an RTX 4060 Laptop and on the Tesla T4 of [Colab and Kaggle](https://anhduckkzz.github.io/streetloom/docs/platforms.html); there is a notebook for each in `notebooks`. For tensors on the GPU you also need PyTorch with CUDA. Extras: `pip install ".[gym]"`, `[mcp]`, `[video]`, `[config]` or `[all]`.

## First drive

```python
import streetloom

env = streetloom.make(map="region", cameras="surround", lidar=True, weather="random")
obs = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([[0.3, 0.0]])   # throttle and steering, -1 to 1
obs["rgb"]     # torch uint8 (world, camera, height, width, 3), already on the GPU
env.step()     # no action: the built-in driver drives
```

Pictures are the simulator's own memory and the next step overwrites them: `clone()` what you want to keep. With `device="cpu"` you get numpy arrays instead.

Without code:

```sh
streetloom render street.jpg --map region --weather sunset
streetloom dataset make out --frames 200 --formats coco,yolo --scenario all
```

## Let an agent drive

```sh
claude mcp add streetloom -- streetloom mcp      # an assistant gets the simulator as tools
streetloom api                                   # the same tools over HTTP, with an OpenAPI description
```

```python
s = streetloom.tools.Session()                   # or in Python, by method or by name
s.start(map="region", seed=4)
s.place("bus", ahead=40, name="bus")
s.call("drive", {"seconds": 6, "until": ["crash"]})     # what happened, who was hit, and the new situation
tools = streetloom.tools.schemas("anthropic")    # the list for a language model; "openai" too
```

Time stands still while the agent thinks. It can say "turn left", change the manner of the built-in driver, hand over a path as points, or work the pedals. It can set traffic lights, place people and vehicles, go back in time, and be judged on [tasks with a score](https://anhduckkzz.github.io/streetloom/docs/tasks.html). Read [Agents and function calling](https://anhduckkzz.github.io/streetloom/docs/agents.html).

## Stop time and try all the ways it could go

```python
for way in env.what_if({
    "brake": (-1, 0),
    "swerve": [(0, .15)] * 10 + [(0, 0)],
    "my planner": lambda obs: planner(obs),
}, seconds=3):
    print(way.name, way.crashed, way.closest)
```

Every option starts from the same moment, with the same traffic and all sensors, and afterwards the world is where it was. `streetloom search` turns this round: it looks for the situations in which your driver crashes, films them, and says how late each crash could still have been avoided. Read [What if](https://anhduckkzz.github.io/streetloom/docs/what-if.html) and [Find failures](https://anhduckkzz.github.io/streetloom/docs/find-failures.html).

## What people can build on it

| Goal | Start here |
|---|---|
| Train a driver in 64 cities at once, with Gymnasium | [Reinforcement learning](https://anhduckkzz.github.io/streetloom/docs/reinforcement-learning.html), `examples/train_ppo.py` |
| Drive through your own neighbourhood, with its real roads and buildings, from OpenStreetMap or OpenDRIVE | [Maps](https://anhduckkzz.github.io/streetloom/docs/maps.html) |
| Test on 18 dangerous situations, or write your own in a few lines | [Scenarios](https://anhduckkzz.github.io/streetloom/docs/scenarios.html) |
| Make the dataset you could not collect | [Datasets](https://anhduckkzz.github.io/streetloom/docs/datasets.html) |
| Test how well an annotation team works | [Check labels](https://anhduckkzz.github.io/streetloom/docs/check-labels.html) |
| Run a detector on the live pictures, in ONNX, TensorRT, OpenVINO or PyTorch | [Models](https://anhduckkzz.github.io/streetloom/docs/models.html), `examples/yolo.py` |
| Give an AI assistant a city to act in | [MCP](https://anhduckkzz.github.io/streetloom/docs/mcp.html) |
| Build an agent with function calling | [Agents](https://anhduckkzz.github.io/streetloom/docs/agents.html), `examples/agent.py` |
| Call it from any language | [HTTP API](https://anhduckkzz.github.io/streetloom/docs/http-api.html) |
| Keep the GPU in one machine and your program in another | [Remote](https://anhduckkzz.github.io/streetloom/docs/remote.html) |
| Add scenarios, rewards, sensors and networks by name | [Plugins](https://anhduckkzz.github.io/streetloom/docs/plugins.html) |

## Speed and memory

One step with 60 vehicles, 60 pedestrians and four outputs for each camera, measured on the RTX 4060 of a laptop. The memory is that of the process, CUDA included.

| | Time | Video memory |
|---|---|---|
| 1 camera, 1280 x 720 | 13.6 ms | 634 MiB |
| 6 cameras, 1280 x 720 | 69.4 ms | 773 MiB |
| 6 cameras with `quality="light"` | 42.4 ms | 710 MiB |
| 6 cameras and a LiDAR | 71.2 ms | 775 MiB |
| 16 worlds, 320 x 180 | 28.7 ms | 654 MiB |
| 64 worlds, 128 x 72, no shadows | 26.6 ms | 494 MiB |
| 256 worlds, vectors only | 11.0 ms | none |

The city is larger than that. Only the parts of textures that a camera sees are loaded, so your network has the rest of the card. The same seed and actions give the same drive, and the same pictures bit for bit on the same machine.

It is a rendered world, and networks notice. [Limits](https://anhduckkzz.github.io/streetloom/docs/limits.html) lists what is simplified or missing; read it before you rely on a result.

## A window for people

To look around a map yourself: on Windows, take `streetloom.exe` and the five city files from the [release page](https://github.com/anhduckkzz/streetloom/releases/latest), put the city files into a folder called `assets` beside the program, and double-click it. No Python needed. The autopilot drives; W A S D or the arrow keys take over, P gives the car back, H lists the keys. Drop an OpenDRIVE file on the window to drive on it. The picture has the pixels of your screen, up to 4K; F11 is full screen.

## In this repository

| Folder | Contents |
|---|---|
| `src`, `shaders` | the engine: simulation, renderer, sensors, live window |
| `python/streetloom` | the package, with the tools for agents, MCP and HTTP servers, command line and dataset writers |
| `docs` | documentation as Markdown and the website; `python docs/build.py` builds both (needs `markdown` and `pygments`) |
| `examples`, `notebooks` | a driver, training, failure search, perception networks; Colab and Kaggle |
| `maps`, `tools` | the maps that come along, and how maps and city data are made |
| `AGENTS.md` | for AI coding agents that use or change this repository |
| `tests` | `pytest tests` and `cargo test --release` |

## Versions

What changed in each version stands in the [changelog](https://anhduckkzz.github.io/streetloom/docs/changelog.html).

## Licence

[MIT](LICENSE). Data you make with it belongs to you. The surfaces, plants and people come from CC0 sources, and [THIRD_PARTY.md](THIRD_PARTY.md) lists the libraries and the MIT projects the vehicles follow. Maps you convert from OpenStreetMap stay under its Open Database Licence.

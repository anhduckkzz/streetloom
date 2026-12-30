<div align="center">

<img src="docs/images/mark.svg" width="96" alt="Three slanted bars, the logo of Streetloom">

# Streetloom

**A whole city on one graphics card.**<br>
An open-source driving simulator for people who train and test self-driving software.

[**Website**](https://anhduckkzz.github.io/streetloom/) &nbsp;|&nbsp; [**Documentation**](https://anhduckkzz.github.io/streetloom/docs/introduction.html) &nbsp;|&nbsp; [**Quickstart**](https://anhduckkzz.github.io/streetloom/docs/quickstart.html) &nbsp;|&nbsp; [**Download**](https://github.com/anhduckkzz/streetloom/releases/latest) &nbsp;|&nbsp; [**What is new in 3.0.0**](https://anhduckkzz.github.io/streetloom/docs/changelog.html)

</div>

![One drive in clear weather, at dusk, in rain and in night rain, side by side](docs/images/weather.webp)

<p align="center"><i>One drive, repeated exactly. Only the weather changes. Rendered live with the default settings.</i></p>

Streetloom is a Python package with an engine in Rust and Vulkan. You call `make`, `reset` and `step`, and get camera pictures, LiDAR, radar, labels and vectors, already on the GPU. It is built for programs first: policies that learn, pipelines that collect data, AI assistants that ask what happens next. A window for people is there too.

## New in 3.0.0: sensors and physics that behave like real ones

![The live scan of a LiDAR with 64 beams: rings on the road around the car, a blind circle close to it, shadows behind the cars](docs/images/lidar-rings.webp)

- **LiDAR as it really comes.** Pulses with a width, two echoes, ghosts on wet roads, the car's own roof, beams that each point a little aside. [Read more](https://anhduckkzz.github.io/streetloom/docs/lidar-radar.html).
- **Radar with the faults trackers must live with**: ghosts off metal and walls, wheels and legs with a speed of their own.
- **Sensors for finding out where you are.** [Inertial unit, satellite receiver, wheel speeds](https://anhduckkzz.github.io/streetloom/docs/vehicle-sensors.html), with drift, noise and no reception in tunnels. Cameras can have a rolling shutter.
- **A car on four springs.** Wheels turn, lock and spin [on their own](https://anhduckkzz.github.io/streetloom/docs/driving.html#tyres), gravel and grass hold less, and cars that dig in roll over.

## Since 2.1.0: labels, HD maps, standards

![One moment as road paint by type, lane lines, drivable area, panoptic classes and HD map, and the same junction surveyed by laser](docs/images/labels.webp)

- **Labels in the layout you already read.** Twenty-one new formats: Cityscapes, BDD100K, Mapillary Vistas, TuSimple, CULane, LLAMAS, MOTChallenge, OpenLane-V2, scene flow and more, [listed by task](https://anhduckkzz.github.io/streetloom/docs/labels.html).
- **The HD map as data.** Lanes and how they connect, paint, crossings, lights, signs. [Save it](https://anhduckkzz.github.io/streetloom/docs/hd-maps.html) as Lanelet2, OpenDRIVE or GeoJSON, drive on your own, or survey it by LiDAR and draw it yourself.
- **Drives for motion forecasting** as Waymo Motion and Argoverse 2, and [ASAM standards](https://anhduckkzz.github.io/streetloom/docs/standards.html): OpenSCENARIO in and out, OpenLABEL, OSI, OpenCRG.
- **Only the hard cases.** Hidden people, [worn paint](https://anhduckkzz.github.io/streetloom/docs/hard-cases.html), night, far lights: `streetloom dataset make out --case worn_lines`.
- **Grade labels that people made.** `streetloom check` [compares them with the truth](https://anhduckkzz.github.io/streetloom/docs/check-labels.html) and lists every mistake.

## Since 2.0.0

- **A new city to look at.** Ray-traced corners, soft shadows and reflections, streets with cracks, patches and dirt, ten species of trees with real leaves, people in clothes that hang and fold, new cars and house fronts.
- **Three qualities.** `fast` is the default, `light` takes about 40 % less time, `photo` follows light over several surfaces for stills and test sets. The labels are the same in all three.
- **Whole cameras by name.** `look="dashcam"`, `"phone"`, `"machine"` and five more set lens, sensor, colours and compression.
- **Cyclists in ordinary traffic**, and `own_car=True` for cameras that look at the car from outside.

If you come from 0.2.0, run `streetloom download city` again. It fetches only the 214 MB that are new.

## What comes out

![One moment as colour, distance, classes, boxes, motion and surface directions](docs/images/layers.webp)

| | |
|---|---|
| **Pictures** | colour, depth, classes, instances, normals, optical flow, events, 2D and 3D boxes, for any number of cameras, fisheyes included |
| **Range sensors** | LiDAR and radar with real beam layouts, echoes, ghosts, rain and motion distortion |
| **Motion** | inertial unit, satellite receiver and wheel speeds, with real errors |
| **Space** | voxel grids with classes and instances, lane maps, a view from above |
| **Known cars** | the sensor sets of nuPlan, Argoverse 2, Waymo, nuScenes, KITTI-360, PandaSet and others: `make(rig="nuscenes")` |
| **Datasets** | COCO, YOLO, KITTI, nuScenes, MMDetection3D, Cityscapes, BDD100K, CULane and many more, video, and questions with answers for vision-language models |
| **Maps** | lanes, topology, paint, lights and signs as data, as Lanelet2, OpenDRIVE and GeoJSON, and as a point cloud |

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
| Drive through your own neighbourhood, from OpenStreetMap or OpenDRIVE | [Maps](https://anhduckkzz.github.io/streetloom/docs/maps.html) |
| Test on 18 dangerous situations, or write your own in a few lines | [Scenarios](https://anhduckkzz.github.io/streetloom/docs/scenarios.html) |
| Make the dataset you could not collect | [Datasets](https://anhduckkzz.github.io/streetloom/docs/datasets.html) |
| Test how well an annotation team works | [Check labels](https://anhduckkzz.github.io/streetloom/docs/check-labels.html) |
| Run a detector on the live pictures, in ONNX, TensorRT, OpenVINO or PyTorch | [Models](https://anhduckkzz.github.io/streetloom/docs/models.html), `examples/yolo.py` |
| Let an AI assistant drive: `claude mcp add streetloom -- streetloom mcp` | [MCP](https://anhduckkzz.github.io/streetloom/docs/mcp.html) |
| Keep the GPU in one machine and your program in another | [Remote](https://anhduckkzz.github.io/streetloom/docs/remote.html) |
| Add scenarios, rewards, sensors and networks by name | [Plugins](https://anhduckkzz.github.io/streetloom/docs/plugins.html) |

## Speed and memory

Measured with version 3.0.0: one step with 60 vehicles, 60 pedestrians and four outputs for each camera, on the RTX 4060 of a laptop. The memory is that of the process, CUDA included.

| | Time | Video memory |
|---|---|---|
| 1 camera, 1280 x 720 | 13.2 ms | 729 MiB |
| 6 cameras, 1280 x 720 | 67.8 ms | 867 MiB |
| 6 cameras with `quality="light"` | 39.0 ms | 826 MiB |
| 6 cameras and a LiDAR | 68.0 ms | 869 MiB |
| 16 worlds, 320 x 180 | 34.5 ms | 736 MiB |
| 64 worlds, 128 x 72, no shadows | 27.6 ms | 606 MiB |
| 256 worlds, vectors only | 20.9 ms | none |

The city is larger than that. Only the parts of textures that a camera sees are loaded, so your network has the rest of the card. The same seed and actions give the same drive, and the same pictures bit for bit on the same machine.

It is a rendered world, and networks notice. [Limits](https://anhduckkzz.github.io/streetloom/docs/limits.html) lists what is simplified or missing; read it before you rely on a result.

## Drive it yourself

On Windows, take `streetloom.exe` and the five city files from the [release page](https://github.com/anhduckkzz/streetloom/releases/latest), put the city files into a folder called `assets` beside the program, and double-click it. No Python needed. The autopilot drives; W A S D or the arrow keys take over, P gives the car back, H lists the keys. Drop an OpenDRIVE file on the window to drive on it. The picture has the pixels of your screen, up to 4K; F11 is full screen.

## In this repository

| Folder | Contents |
|---|---|
| `src`, `shaders` | the engine: simulation, renderer, sensors, live window |
| `python/streetloom` | the package, with command line, MCP server and dataset writers |
| `docs` | documentation as Markdown and the website; `python docs/build.py` builds both (needs `markdown` and `pygments`) |
| `examples`, `notebooks` | a driver, training, failure search, perception networks; Colab and Kaggle |
| `maps`, `tools` | the maps that come along, and how maps and city data are made |
| `tests` | `pytest tests` and `cargo test --release` |

## Licence

[MIT](LICENSE). Data you make with it belongs to you. The surfaces, plants, people and most car shapes come from CC0 sources, listed with the libraries in [THIRD_PARTY.md](THIRD_PARTY.md). Maps you convert from OpenStreetMap stay under its Open Database Licence.

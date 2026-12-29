# Streetloom

[Website](https://anhduckkzz.github.io/streetloom/) | [Documentation](https://anhduckkzz.github.io/streetloom/docs/)

A lightweight driving simulator for reinforcement learning, planning, perception and end-to-end driving. Written in Rust and Vulkan, driven from Python. Its main goal is to use as little VRAM as possible without lowering the quality of the data.

![Street in daylight with cars around the ego](docs/images/street.jpg)

![Bus and cars at a junction](docs/images/traffic.jpg)

- **What if**: stop at any moment, continue it in several ways side by side, and compare how each ends, with all sensors.
- **Finds failures**: `streetloom search` looks for the situations in which your driver crashes, films them, and tells how late each crash could still have been avoided.
- **Made for programs**: a Python package, an MCP server for AI assistants, a command line, configuration files, and a server for simulators on other machines. All use the same names for maps, weather and scenarios.
- **Light**: 6 cameras at 1280 x 720 in a city with 1.33 GB of assets take 0.5 to 0.7 GB of VRAM, because only the parts of textures that the cameras see are loaded.
- **Runs without a screen**: on Windows and Linux, and natively on the free GPUs of Colab and Kaggle.
- **Many worlds at once**: one process runs up to hundreds of worlds, with images already on the GPU for PyTorch.
- **Many kinds of data**: RGB, depth, semantic, instance, normals, optical flow, events, bounding boxes, LiDAR, radar, voxels, lane maps.
- **Works with your framework**: datasets for PyTorch, COCO, YOLO, KITTI, nuScenes and MMDetection3D, and networks in ONNX, TensorRT, OpenVINO and TorchScript.
- **Repeatable**: the same seed and actions give the same result.
- **Real maps**: reads OpenDRIVE and OpenStreetMap.

## Installation

Streetloom is not on PyPI yet, so build it once from source. You need [Rust](https://rustup.rs); the shaders are compiled already.

```sh
git clone https://github.com/anhduckkzz/streetloom
cd streetloom
cargo build --release --locked
pip install .
streetloom download city        # 1.33 GB, once
streetloom doctor               # says what is missing, if anything
```

You need 64-bit Windows or Linux, Python 3.8 or newer, and an NVIDIA GPU with mesh shaders (Turing or newer) with its ordinary driver. Tried on an RTX 4060 Laptop with Windows 11 and on the Tesla T4 of Colab and Kaggle. For tensors on the GPU you also need PyTorch with CUDA. Extras: `pip install ".[gym]"`, `[mcp]`, `[video]`, `[config]` or `[all]`.

## Quick start

```python
import streetloom
env = streetloom.make(worlds=1, map="region", cameras="surround", lidar=True, device="cuda", weather="random")
obs = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([[0.3, 0.0]])  # throttle, steering in [-1, 1]
obs["rgb"]  # torch uint8 (world, camera, height, width, 3), already on the GPU
env.step()  # no action: the built-in driver drives
```

Images are the simulator's own memory and the next step overwrites them: `clone()` what you want to keep. With `device="cpu"` they are numpy arrays that point into the simulator too: `copy()` them before `env` is closed or no longer referenced.

Without code:

```sh
streetloom render street.jpg --map region --weather sunset
streetloom dataset make out --frames 200 --formats coco,yolo --scenario all
streetloom init run.toml && streetloom run run.toml --set env.weather=rain
```

## Connect it

| Way | How |
|---|---|
| AI assistants | `claude mcp add streetloom -- streetloom mcp`, or the command `streetloom mcp` in the settings of another program |
| Another machine | `streetloom serve --host 0.0.0.0 --token SECRET` there, `streetloom.connect("host:7077", token="SECRET", map="region")` here |
| Gymnasium | `gymnasium.make_vec("streetloom/Drive-v0", num_envs=64)` after `import streetloom.gym` |
| Your own parts | `@streetloom.plugins.scenario`, `reward`, `sensor` and `network` give a function a name that works everywhere |

`examples/drive.py` is a hand-written driver to start from, `examples/train_ppo.py` learns one. `notebooks` has one each for Colab and Kaggle.

## Documentation

Read it at [anhduckkzz.github.io/streetloom/docs](https://anhduckkzz.github.io/streetloom/docs/). `docs/pages` holds it as Markdown, from installation to the network protocol. `python docs/build.py` (needs `markdown` and `pygments`) makes the website in `docs/site`, with search and an API reference.

## Watching it live

`streetloom.exe` (Windows) opens a window onto the running city, to try out maps. Keep it in `bin`, with the city data in `assets`, and double-click it. The autopilot drives; W A S D or the arrow keys take over, hold S at rest to reverse, P gives the car back. Move the mouse for the bar at the bottom, with menus for the view, the camera rigs, colour, depth or classes, and the weather. H lists the keys. Drop an OpenDRIVE file on the window to drive on it. `streetloom.exe 1280x720` draws smaller pictures for slower graphics cards.

## The default city

**Assets** (`assets/city.lsp` with its parts `.1` to `.3`, 1.33 GB in total, baked by `tools/fetch_city.py` and then `tools/bake_city.py`): 688 meshes, 1105 textures, 13 styles of house front, 25 high-rise fronts, 12 types of vehicle, 8 pedestrians x 9 poses, trees, signs, lamps, street furniture, decals.

The engine adds instanced balcony decks, rails and entrance canopies to selected facade bays at load time. These surfaces share the building instance ID and participate in depth, shadows and LiDAR. Virtual rooms behind glazing, dashboard details and the steering wheel affect shading only. Sensor depth stops at the exterior surface. Rebuild the viewer and library from this source to see these changes with the original city pack.

**World**: 8 x 8 tiles of 128 m that wrap around, so the map has no edge. Cars follow each other by IDM, stop at lights, give way to people and turn; pedestrians cross only when the light allows it. Cars and people more than 300 m from the ego are moved closer.

**Measured** (time per step, including the simulation of 60 cars + 60 people and all four outputs RGB, depth, semantic, instance; memory of the process):

| Configuration | RTX 4060 Laptop | Colab T4 |
|---|---|---|
| 1 camera, 1280 x 720 | 12.6 ms, 549 MiB | 15.3 ms, 419 MiB |
| 6 cameras, 1280 x 720 | 34.9 ms, 729 MiB | 51.0 ms, 536 MiB |
| the same, read back to the CPU | 39.6 ms, 572 MiB | 54.7 ms, 536 MiB |
| 6 cameras and a LiDAR | 40.7 ms, 778 MiB | 63.0 ms, 564 MiB |
| 16 worlds, 320 x 180 | 22.0 ms, 608 MiB | 25.6 ms, 446 MiB |
| 64 worlds, 128 x 72, no shadows | 23.0 ms, 492 MiB | 44.1 ms, 341 MiB |
| 256 worlds, vectors only | 12.7 ms | 54.2 ms |

The Colab column was measured with an earlier build. The laptop column includes the memory of CUDA, except where images go to the CPU.

**OpenDRIVE maps**: `streetloom.make(map="hills")`. Roads, lanes, markings, lights and signs come from the file; buildings, trees and objects are placed by `map_seed`. `maps/hills.xodr` is a test town with curves and slopes of up to 7.5%, made by `tools/make_map.py`. Two real maps of Braunschweig (DLR, CC BY 4.0) and 21 sample maps of esmini have also been tried. If roads on the map come to an end and the ego gets there, `truncated` is true and `info["flags"]` contains `TRIP_END`.

## More features

Unless the table says otherwise, everything below is off by default and costs nothing when unused. Every parameter is described in the docstrings of `streetloom.Env`, `streetloom.scenario`, `streetloom.replay` and `streetloom.osm`.

```python
import math, streetloom
from streetloom import scenario

def cut_in(world, rng):                                  # runs whenever a world starts
    car = world.car(ahead=-12, lane=1, speed=11)         # 12 m behind the ego, one lane to the left
    world.when(lambda w: car.ahead > 10, lambda: car.change_lane(-1))
    world.when(lambda w: car.ahead > 18, lambda: car.brake(5))

env = streetloom.make(
    scenario=cut_in, tyres=True, weather="rain", device="cpu",
    outputs=("rgb", "depth", "normal", "flow", "events", "boxes"),
    cameras=[dict(width=960, height=540, exposure="auto", noise=True, tone="standard"),
             dict(width=640, height=640, lens="equidistant", fov=200, z=1.0, x=2.0)],   # fisheye with its own size
    lidar=["os1_128", dict(beams=16, steps=512, fov=120)], radar="front")
env.record("drive.lsr")
obs = env.reset(seed=0)
for _ in range(20): obs, *_ = env.step()
env.stop_recording(); env.close()
for obs in streetloom.Replay("drive.lsr", cameras="front", device="cpu"): pass       # replay with another camera
```

| Feature | How to use it |
|---|---|
| Cars change lanes, merge, avoid obstacles; trucks and buses swing out before they turn | automatic; `car.change_lane(1)`, `car.tune(...)` |
| Scenarios | `scenario=`: 18 ready-made ones, see below, or your own function; place and steer single cars and people, slippery patches |
| Tyres, engine, gearbox and stability control of the ego | on by default; `tyres=False` for the simple model |
| Collisions by mass, swaying bodies | always on |
| Recording and replay | `env.record`, `streetloom.Replay`; about 0.6 MB per hour per world |
| LiDAR | ready-made models (`streetloom.LIDARS`), the angle of each beam, noise, materials, rain and fog, motion distortion, several LiDARs |
| Radar | `radar="front"`, `"corner"` or a dict: velocity, angle, distance |
| Sensors of known datasets | `make(rig="nuscenes")`, see below |
| Datasets: COCO, YOLO, KITTI, nuScenes, MMDetection3D, video, questions and answers | `streetloom.Dataset`, see below |
| 2D and 3D bounding boxes | `"boxes"` in `outputs`, see `streetloom.BOX` |
| Exposure, noise, tone, size and lens per camera | in the dict of each camera |
| Motion blur, sun flare, raindrops on the lens | `shutter=.02`, `flare=1`, `drops=1` in the dict of a camera, see below |
| Outlines and lane map | `streetloom.edges`, `env.lanes()`, see below |
| Optical flow, normals, events | `"flow"`, `"normal"`, `"events"` in `outputs` |

**Sensors of known datasets**: `streetloom.make(rig="nuscenes")` gives the cameras, LiDARs and radars of a real car, with their places, angles, lenses, picture sizes and beams.

| `rig=` | Cameras | LiDARs | Radars | Video memory |
|---|---|---|---|---|
| `"nuplan"` | 8 of 1920 x 1080 | 5 | | 859 MiB |
| `"argoverse2"` | 9 of 2048 x 1550 | 2 | | 1058 MiB |
| `"waymo"` | 5 of 1920 x 1280 or 886 | 5 | | 773 MiB |
| `"ncore"` | 7 of 1920 x 1080 | 1 | 5 | 1094 MiB |
| `"nuscenes"` | 6 of 1600 x 900 | 1 | 5 | 676 MiB |
| `"kitti360"` | 2 of 1408 x 376, 2 fisheyes of 1400 x 1400 | 2 | | 577 MiB |
| `"pandaset"` | 6 of 1920 x 1080 | 2 | | 843 MiB |
| `"pccr_r1"`, `"pccr_r9"` (truck) | 8, 7 of 1280 x 720 | 1 | | 634, 591 MiB |

`rig_scale=.5` halves the width and height of the pictures. What else you give replaces that part: `make(rig="waymo", lidar=None)`. `streetloom.rig("waymo")` returns it all as a dict to change. The names of the sensors are in `label`: `[c["label"] for c in env.camera_list]`. The numbers come from one published calibration of each dataset; `streetloom.rigs.APPROXIMATE` lists what had to be estimated, such as the places of the LiDARs of nuPlan, `streetloom.rigs.RATES` has how often the real sensors measure, and `streetloom/rigs.py` says what differs from the originals.

**Maps from OpenStreetMap**: `streetloom.make(map="area.osm")`, or convert first so that it opens faster:

```sh
streetloom convert area.osm area.xodr        # --left-hand: drive on the left; --bounds SOUTH WEST NORTH EAST: cut out an area
```

Download `.osm` files from openstreetmap.org under Export. The data belongs to the OpenStreetMap contributors under the ODbL 1.0 licence: when you share a converted map you must name the source and keep that licence (the converter already writes this into the file). Taken from the file: the shape of roads, number of lanes, turn lanes, one-way streets, speeds, pavements, parking, bridges, tunnels, water, ferries, fields, woods, parks and housing areas, dirt roads (`--tracks` for farm and forest tracks), roundabouts, lights, stop and give-way signs, crossings, turn restrictions. Not in the file and therefore inferred: widths, radii of bends, the shape of junctions, slopes up to bridges. Missing: ground elevation (flat), real buildings, cycle lanes, turn restrictions that pass through a road section, `.pbf` files.

**The region**: `streetloom.make(map="region")`, or in the live window `streetloom.exe --map maps/region.xodr`. 27.8 km of invented roads, written by `tools/make_region.py`: a dense city with one-way streets and a six-way junction, an underpass, streets and a viaduct on three levels, a motorway with ramps and a flyover, a river with a bridge, a tunnel and a ferry, a roundabout, suburbs with detached houses and gardens, farmland, forest and dirt tracks.

### Scenarios

`make(scenario="all")` draws one of all 18 anew for each world and start; `scenario="accidents"` only from those where the ego is a victim or gets into an accident.

| Group | Names |
|---|---|
| Surprises | `hard_brake`, `cut_in`, `sudden_stop`, `broken_down`, `person_steps_out`, `child_runs_out`, `children_play`, `person_falls`, `cyclist_falls`, `cyclist_swerves`, `traffic_jam`, `black_ice`, `red_light_runner` |
| Accidents | `pile_up` (several cars run into each other ahead), `rear_ended`, `sideswiped`, `wrong_side`, `t_boned`: others hit the ego |

People who are hit fall and stay down, bicycles tip over and throw their rider off. A scenario sets the scene; whether it comes to a collision depends on how the ego drives.

### Datasets

```python
env = streetloom.make(map="region", cameras="surround", outputs=streetloom.dataset.OUTPUTS, scenario="all", weather="random", device="cpu")
with streetloom.Dataset("out", env, formats=("coco", "yolo", "video", "vqa")) as d:
    env.reset(seed=1)
    for _ in range(2000): d.step()                  # every tenth step is written
rows = streetloom.dataset.Frames("out").find(classes="person", nearer=15, weather="rain")
```

Or without code: `streetloom dataset make out --frames 500 --formats coco,yolo,vqa --scenario all`, then `streetloom dataset find out --class person --nearer 15`.

| Format | Contents |
|---|---|
| `coco` | boxes, masks (RLE), track, distance, speed, share that can be seen, 3D box |
| `yolo`, `yolo_seg` | boxes or outlines for Ultralytics, with `data.yaml` |
| `kitti` | 3D labels, calibration, LiDAR |
| `nuscenes` | the tables of nuScenes v1.0 with all cameras and the LiDAR |
| `mmdet3d` | the same, with the info files that MMDetection3D reads |
| `video` | an mp4 for each scene and camera |
| `vqa` | questions with answers about pictures and scenes, for vision-language models (layout of LLaVA) |
| `maps` | depth, classes and instances as PNG |

`frames.jsonl` is always written and holds everything known about each frame; `Frames(...).find` searches it by class, distance, movement, weather, light, event, scenario or a function of your own. Whole scenes go to `train` or `val`. The nuScenes tables were read with the official devkit, and the info files with the dataset class of MMDetection3D 1.4. No 3D detector was trained on them yet.

### Networks

```python
from streetloom import models
from streetloom.torch_data import Files, Live

net = models.load("detector.onnx")                            # or .engine (TensorRT), .xml (OpenVINO), .ts, .pt2
answer = net(models.pictures(obs["rgb"][:, 0]))
models.export(my_network, "mine.engine", (1, 3, 640, 640), half=True)

train = Files("out", "train", ("boxes", "masks"))             # PyTorch datasets: from files,
fresh = Live(dict(worlds=4, scenario="all"), "depth")         # or straight from the simulator
```

`examples` has scripts that try YOLO, DeepLabV3 and Depth Anything V2 on the simulator. The results are in `docs/pages/models.md`, the speed of each format in `docs/pages/model-formats.md`.

### Voxels

`make(voxels=True)` adds `obs["voxel"]`: what fills the space round the car, as a grid of 200 x 200 x 16 cubes of 40 cm (the layout of Occ3D-nuScenes) with the class numbers of `semantic`, 0 where nothing is. `obs["voxel_instance"]` says which object it is. `voxels=dict(x=(0, 50), y=(-20, 20), z=(-1, 4), size=.2)` makes another grid.

`streetloom.voxel` has `occ3d` (the labels of Occ3D-nuScenes, 17 = free) and `seen` (which cubes the cameras can see). A cube counts as filled when a surface runs through it, so closed things are hollow. It needs a GPU with ray tracing. In `streetloom.exe`, key 7 shows the voxels.

### Effects of the lens

Three settings in the dict of a camera change its colours only; labels, depth and boxes stay as they are. All are 0 by default, and the same seed gives the same picture.

- `shutter`: seconds the shutter stays open, for motion blur. It follows the motion of each pixel, up to 32 pixels to either side, and is centred on the moment of the labels. Wheels blur with their car, not with their spin.
- `flare`: glare, star and reflections when the sun is in the picture or just outside it and nothing hides it.
- `drops`: raindrops on the glass while it rains. They sit, dry up, or run down.

Sensor noise is added after them, as in a real camera. For six cameras of 1280 x 720 on a laptop RTX 4060, blur takes about 3.5 ms and 67 MiB, flare and drops under 1 ms each. In `streetloom.exe`, L switches them on and off.

### Outlines and lane map

For guiding image and video generators, next to colour, depth and classes:

```python
outline = streetloom.edges(obs["rgb"])                      # 255 on outlines, on the GPU, all cameras at once
lanes = env.lanes(radius=80)                                # lines in the car's frame
picture = streetloom.draw_lanes(env.camera_list[0], lanes)  # as that camera would see them, any lens
plan = streetloom.lane_plan(lanes)                          # from above
```

`lanes` holds the centre of every lane, dividers, the middle of the road, the outer edges of the lanes, the ways through junctions, crossings and stop lines, each with its points and the number of its lane. Nothing hides the lines in `draw_lanes`; compare with `depth` if you need that.

### Neural rendering

`make(neural="natural")` adds `obs["neural"]`: the pictures of `rgb` repainted by a small network to look more like those of a real camera. Labels, depth and boxes stay as they are. `neural` also takes a function, so that any other network fits in. It needs PyTorch. The weights are those of [HyPER-GAN](https://github.com/stefanos50/HyPER-GAN) (MIT), downloaded the first time, 25 MB each: `natural`, `cityscapes`, `vistas`. Pictures are repainted one by one, so fine detail may flicker; `neural=dict(weights="natural", steady=.8)` with the output `"flow"` calms it. See `streetloom.neural`.

## Missing or still simple

- The default map is a grid of right-angled junctions with flat roads; `maps/region.xodr` has the variety. Signs without a model are not shown and are reported when the map is opened. Ferries sail but take no cars. Dirt roads look like dirt and drive like asphalt. The land beside roads is gently rolling, there are no mountains. On dense real maps, where junctions lie closer together than a car is long, cars still brush each other now and then.
- Pedestrians do not avoid each other. In bends too tight for two long vehicles, the later one waits for the other to pass; rarely they still brush for an instant (1 of 36 test runs), when the bend lies right next to a junction. Traffic follows its lanes until it is hit, and only the ego has a tyre and engine model. Riders and people who fall go through prepared poses, their bodies are not simulated. Nearby paint, glass and puddles combine approximate screen-space material reflections with an environment fallback. Off-screen buildings are synthetic. Cars do not dent or roll over. Reverse is a low-speed parking model in the viewer only.
- Fisheye cameras are assembled from ordinary projections, not traced through the lens. The event camera is computed once per step and does not simulate single microseconds.
- Street lamps and headlamps cast no shadows.
- All worlds in an `Env` share one map; weather, traffic and ego are their own.
- Radar rays travel straight, without multiple reflections. `sensors=["imu"]` gives acceleration and yaw rate without noise; there is no GNSS.

## Building it yourself

You need Rust. The shaders are already compiled; only if you change them do you need `glslangValidator` (part of the Vulkan SDK) and `sh build_shaders.sh` first.

```sh
cargo build --release --locked
```

The viewer is built along with it as `target/release/streetloom-viewer.exe`; `bin/streetloom.exe` is a copy of that file.

A source checkout installed with `pip install -e .` finds the library in `bin`, then in `target/release`. `pip wheel . --no-deps` makes a package with the library inside.

## Tests

```sh
cargo test --release --lib
python -m pytest tests
```

## What is where

| Place | Contents |
|---|---|
| `src`, `shaders` | simulation and renderer |
| `python/streetloom` | Python library |
| `examples`, `tests` | examples and tests |
| `tools` | makes the city assets, vehicle models and the test map |
| `maps` | the region and a small test town, as OpenDRIVE |
| `docs`, `notebooks` | the documentation, its website, and notebooks for Colab and Kaggle |

## Sources and licence

All city assets come from CC0 sources: Poly Haven, ambientCG, MakeHuman data. The shapes of most vehicles come from free CC0 models, listed in [THIRD_PARTY.md](THIRD_PARTY.md); other vehicles, shop signs and traffic lights are made by the tools in this repository, and shop names are invented.

Everything made for this project is under the [MIT licence](LICENSE). Licences of the Rust libraries inside the built programs: [THIRD_PARTY.md](THIRD_PARTY.md).

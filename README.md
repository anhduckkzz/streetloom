# Streetloom

A lightweight driving simulator for reinforcement learning, planning, perception and end-to-end driving. Written in Rust and Vulkan, driven from Python. Its main goal is to use as little VRAM as possible without lowering the quality of the data.

![Street in daylight with cars around the ego](docs/images/street.jpg)

![Bus and cars at a junction](docs/images/traffic.jpg)

- **Light**: 6 cameras at 1280 x 720 in a city with 1.33 GB of assets take about 0.5 GB of VRAM, because only the parts of textures that the cameras see are loaded.
- **Many worlds at once**: one process runs up to hundreds of worlds, with images already on the GPU for PyTorch.
- **Many kinds of data**: RGB, depth, semantic, instance, normals, optical flow, events, bounding boxes, LiDAR, radar.
- **Repeatable**: the same seed and actions give the same result.
- **Real maps**: reads OpenDRIVE and OpenStreetMap.

## Installation

You need 64-bit Windows, Python 3.8 or newer with numpy, and a GPU that supports Vulkan mesh shaders. So far it has only been tried on an RTX 4060 Laptop with 8 GB and Windows 11. To receive tensors on the GPU you also need PyTorch with CUDA.

The source does not include the built library or the city data; both are under Releases:

```sh
git clone https://github.com/anhduckkzz/streetloom
cd streetloom
gh release download v0.1.0 --pattern "city.lsp*" --dir assets
gh release download v0.1.0 --pattern "streetloom.dll" --dir bin
pip install -e .
python examples/drive.py
```

Without `gh`, download by hand from the Releases page: the four `city.lsp*` files go into `assets`, `streetloom.dll` into `bin`.

## Quick start

```python
import streetloom
env = streetloom.make(worlds=1, cameras="surround", lidar=True, device="cuda", weather="random")
obs = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([[0.3, 0.0]])  # throttle, steering in [-1, 1]
obs["rgb"]  # torch uint8 (world, camera, height, width, 3), already on the GPU
env.step()  # no action: the built-in driver drives
```

Images are the simulator's own memory and the next step overwrites them: `clone()` what you want to keep. If you need only some images, pass `outputs=("depth", "semantic")`: the others then take no VRAM. `examples/drive.py` is a hand-written driver to start from.

Images on the CPU (`device="cpu"`) also point straight into the simulator's memory: reading them after the `Env` is closed or no longer referenced crashes Python. Keep `env` alive, or `copy()` the images first.

## Watching it live

`streetloom.exe` (Windows) opens a window onto the running city. Keep it in `bin`, with the city data in `assets`, and double-click it. The autopilot drives; W A S D or the arrow keys take over, P gives the car back. 1 to 4 choose the view (behind the car, from the car, from above, free flight), T the weather, N day or night, V colour, depth or classes, R another place, F11 full screen, and H shows all keys. Drop an OpenDRIVE file on the window to drive on it. `streetloom.exe 1280x720` draws smaller pictures for slower graphics cards.

## The default city

**Assets** (`assets/city.lsp` with its parts `.1` to `.3`, 1.33 GB in total, baked by `tools/fetch_city.py` and then `tools/bake_city.py`): 688 meshes, 1105 textures, 13 styles of house front, 25 high-rise fronts, 12 types of vehicle, 8 pedestrians x 9 poses, trees, signs, lamps, street furniture, decals.

**World**: 8 x 8 tiles of 128 m that wrap around, so the map has no edge. Cars follow each other by IDM, stop at lights, give way to people and turn; pedestrians cross only when the light allows it. Cars and people more than 300 m from the ego are moved closer.

**Measured on an RTX 4060 Laptop with 8 GB** (time per tick, including the simulation of 60 cars + 60 people and all four outputs RGB, depth, semantic, instance):

| Configuration | ms | VRAM of the process |
|---|---|---|
| 6 x 720p, antialiasing, read back to the CPU | 32.8 | 0.50 GB |
| 6 x 720p, antialiasing, left on the GPU | 28.0 | 0.49 GB |
| with LiDAR 64 beams x 1024 | 27.9 | 0.47 GB |
| 6 x 1080p, left on the GPU | 44.0 | 0.66 GB |
| 16 worlds, 320 x 180, with shadows | 11.7 | 0.36 GB |
| 64 worlds, 128 x 72, no shadows | 15.0 | 0.24 GB |
| 256 worlds, vectors only (called from Python) | 6.2 | 0 |

**OpenDRIVE maps**: `streetloom.make(map="maps/hills.xodr")`. Roads, lanes, markings, lights and signs come from the file; buildings, trees and objects are placed by `map_seed`. `maps/hills.xodr` is a test town with curves and slopes of up to 7.5%, made by `tools/make_map.py`. Two real maps of Braunschweig (DLR, CC BY 4.0) and 21 sample maps of esmini have also been tried. If roads on the map come to an end and the ego gets there, `truncated` is true and `info["flags"]` contains `TRIP_END`.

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
| Cars change lanes, merge, avoid obstacles | automatic; `car.change_lane(1)`, `car.tune(...)` |
| Scenarios | `scenario=`: 6 ready-made ones (`scenario.ALL`) or your own function; place and steer single cars and people, slippery patches |
| Tyres, engine, gearbox and stability control of the ego | on by default; `tyres=False` for the simple model |
| Collisions by mass, swaying bodies | always on |
| Recording and replay | `env.record`, `streetloom.Replay`; about 0.6 MB per hour per world |
| LiDAR | ready-made models (`streetloom.LIDARS`), the angle of each beam, noise, materials, rain and fog, motion distortion, several LiDARs |
| Radar | `radar="front"`, `"corner"` or a dict: velocity, angle, distance |
| 2D and 3D bounding boxes | `"boxes"` in `outputs`, see `streetloom.BOX` |
| Exposure, noise, tone, size and lens per camera | in the dict of each camera |
| Optical flow, normals, events | `"flow"`, `"normal"`, `"events"` in `outputs` |

**Maps from OpenStreetMap**: `streetloom.make(map="area.osm")`, or convert first so that it opens faster:

```sh
python -m streetloom.osm area.osm area.xodr        # --left-hand: drive on the left; --bounds SOUTH WEST NORTH EAST: cut out an area
```

Download `.osm` files from openstreetmap.org under Export. The data belongs to the OpenStreetMap contributors under the ODbL 1.0 licence: when you share a converted map you must name the source and keep that licence (the converter already writes this into the file). Taken from the file: the shape of roads, number of lanes, turn lanes, one-way streets, speeds, pavements, parking, bridges, tunnels, roundabouts, lights, stop and give-way signs, crossings, turn restrictions. Not in the file and therefore inferred: widths, radii of bends, the shape of junctions, slopes up to bridges. Missing: ground elevation (flat), real buildings, cycle lanes, turn restrictions that pass through a road section, `.pbf` files.

## Missing or still simple

- The default map is a grid of right-angled junctions with flat roads. Signs without a model are not shown and are reported when the map is opened. Bridges have no piers or railings, tunnels no ceilings or walls of their own.
- Pedestrians do not avoid each other. In bends too tight for two long vehicles, the later one waits for the other to pass; rarely they still brush for an instant (1 of 36 test runs), when the bend lies right next to a junction. Traffic follows its lanes until it is hit, and only the ego has a tyre and engine model. Paint and glass of cars reflect the sky and an invented row of houses, not the real scene. Cars do not dent or roll over and cannot reverse yet, and people who are hit do not fall.
- Fisheye cameras are assembled from ordinary projections, not traced through the lens. The event camera is computed once per step and does not simulate single microseconds.
- Reflections in puddles only know whether something is in the way and do not mirror its picture. Street lamps and headlamps cast no shadows.
- All worlds in an `Env` share one map; weather, traffic and ego are their own.
- Radar rays travel straight, without multiple reflections. There is no IMU or GNSS yet.

## Building it yourself

You need Rust. The shaders are already compiled; only if you change them do you need `glslangValidator` (part of the Vulkan SDK) and `sh build_shaders.sh` first.

```sh
cargo build --release --locked
```

The viewer is built along with it as `target/release/streetloom-viewer.exe`; `bin/streetloom.exe` is a copy of that file.

Python looks for the library in `bin`, then in `target/release`.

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
| `maps` | an OpenDRIVE test map |

## Sources and licence

All city assets come from CC0 sources: Poly Haven, ambientCG, MakeHuman data. Vehicles, shop signs and traffic lights are made by the tools in this repository, and shop names are invented.

Everything made for this project is under the [MIT licence](LICENSE). Licences of the Rust libraries inside the built programs: [THIRD_PARTY.md](THIRD_PARTY.md).

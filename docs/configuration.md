# Configuration files

> A whole run in one file: what to simulate, how long, and what to write. Easy to keep, compare and share.

```bash
streetloom init run.toml          # writes the example below
streetloom run run.toml
```

# streetloom run run.toml
plugins = []                      # modules to load first, such as "my_package.scenarios"

[env]                             # everything that streetloom.make() takes
map = "region"                    # "city", "region", "hills", or the path of an .xodr or .osm file
weather = "random"                # or "clear", "rain", "night", ...
scenario = ["cut_in", "child_runs_out", "pile_up"]   # one of them at every start; "all" for every one that there is
worlds = 1
cameras = "front"                 # or "surround", or rig = "nuscenes" instead, or a list of tables, see below
width = 1280
height = 720
outputs = ["rgb", "depth", "semantic", "instance", "boxes"]
device = "cpu"                    # "cuda" leaves the pictures on the GPU as PyTorch tensors
# lidar = "os1_128"
# neural = "natural"

# [[env.cameras]]                 # one table for each camera, instead of the line above
# x = 1.2
# yaw = 0
# fov = 90

[run]
seed = 1
# steps = 2000                    # how long to drive without [dataset]
# policy = "my_package:drive"     # gets the observations, returns the actions; the built-in driver drives without it

[dataset]
folder = "out"
formats = ["coco", "yolo"]
frames = 100                      # for each world
every = 10                        # steps between two frames
scene = 20                        # frames until a new scene starts

TOML, JSON and YAML all work, by the ending of the file.

## The parts

| Part | Contents |
|---|---|
| `plugins` | modules to load first, so that their [names](plugins) can be used |
| `[env]` | everything that [`make`](settings) takes, with the same names |
| `[run]` | `seed`, `steps`, and `policy` as `module:function` |
| `[dataset]` | `folder`, `formats`, `frames` for each world, `every`, `scene`, `val`, and the other settings of a [dataset](datasets). Leave this part out to only drive |

Unknown settings are refused, with the nearest name that exists:

```text
[env]: unknown setting 'wether'; did you mean 'weather'? Choose from ...
```

## Change single values

```bash
streetloom run run.toml --set env.weather=night --set env.worlds=8 --set 'env.scenario=["cut_in","pile_up"]'
```

What follows `=` is read as JSON if it can be, else as text.

## Your own driver

`policy` names a function that gets the observations and returns the actions:

```python title="my_package.py"
import numpy as np

def drive(obs):
    return np.stack([np.full(len(obs["ego"]), .2), -obs["ego"][:, 7]], 1)
```

```toml title="run.toml"
[run]
policy = "my_package:drive"
```

## From Python

```python
import streetloom

c = streetloom.config.load({"env": {"cameras": None, "device": "cpu"}, "run": {"steps": 50}}, {"env.worlds": 4})
summary = streetloom.config.run(c, say=None)
print(summary)                                    # steps, crashes, red lights, metres

env = c.make()                                    # or only the environment
env.close()
```

`load` takes the path of a file or a dict. `c.to_dict()` gives everything back, for your experiment tracker.

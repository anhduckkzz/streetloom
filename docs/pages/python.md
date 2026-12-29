title: Python
description: The full interface: make an environment, reset it, step it, and reach into the world while it runs.

## Make

```python
import streetloom

env = streetloom.make(
    worlds=4,                          # independent worlds, stepped together
    map="region",                      # a name, an .xodr or an .osm file
    cameras="front",                   # or "surround", a list of dicts, or None
    width=640, height=360,
    outputs=("rgb", "depth", "semantic", "boxes"),
    weather="random",
    device="cpu",                      # "cuda" for tensors that stay on the GPU
)
```

`make` takes about sixty settings, all optional. [Settings](settings) explains each. A setting that does not exist raises an error, so typing mistakes do not pass unnoticed.

## Reset and step

```python
obs = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([[0.3, 0.0]] * 4)
```

| Value | Contents |
|---|---|
| `obs` | a dict, see [Observations](observations) |
| `reward` | one number for each world |
| `terminated` | the car crashed, left the road or left its route |
| `truncated` | the episode reached `max_steps` or the end of the map |
| `info["flags"]` | what exactly happened, see [flags](observations#flags) |
| `info["ego_before_reset"]` | the state of the car before a finished world started again |
| `info["steps"]` | steps since the start of each episode |

Finished worlds start again at once, and `obs` already shows the new start. With `auto_reset=False` you do it yourself: `env.reset(worlds=[2])`.

## On the GPU

With `device="cuda"` the pictures are PyTorch tensors in the simulator's own video memory. Nothing is copied through the processor.

```python notest
env = streetloom.make(worlds=64, cameras="front", width=128, height=72, outputs=("rgb",), device="cuda")
obs = env.reset(seed=0)
x = obs["rgb"][:, 0].permute(0, 3, 1, 2).float() / 255       # a new tensor: safe to keep
```

## While it runs

```python
env.set_weather("sunset", fog=0.01, world=2)                   # now, for one world
world = env.world(0)                                           # its cars, people and triggers
world.car(ahead=25, speed=3, kind="bus")
env.lanes(world=0, radius=60)[0]["kind"]                       # the lane map round the car
env.stats()["vram_mib"]                                        # video memory of the process
env.close()
```

[Scenarios](scenarios) shows everything that a `world` can do.

## A policy of your own

```python
import numpy as np

def drive(obs):
    """Follows the route and brakes for what is ahead."""
    ego, route, objects = obs["ego"], obs["route"], obs["objects"]
    target = route[:, 2]                                                   # a point some metres along the route
    steering = np.clip(2 * np.arctan2(target[:, 1], target[:, 0]), -1, 1)
    near = (objects[..., 7] > 0) & (objects[..., 1] > 0) & (np.abs(objects[..., 2]) < 1.8)
    gap = np.where(near, objects[..., 1], 99).min(1)
    wanted = np.minimum(8, np.maximum(gap - 8, 0) * .5)
    red = (ego[:, 9] > 1) & (ego[:, 10] < 15)
    return np.stack([np.where(red, -1, np.clip((wanted - ego[:, 3]) * .4, -1, 1)), steering], 1)

with streetloom.make(worlds=8, cameras=None, device="cpu") as env:
    obs = env.reset(seed=0)
    for _ in range(100): obs, reward, terminated, truncated, info = env.step(drive(obs))
```

`examples/drive.py` in the repository has a more careful one.

## Several environments

Each environment has its own renderer and memory. One with many worlds is much cheaper than many with one, because meshes and textures are shared. Use several only for different maps or sensors.

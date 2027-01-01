# Plugins

> Give your scenario, reward, sensor, network, camera rig or map a name, and use it everywhere by that name.

A plugin is an ordinary function or dict that you register. From then on its name works in `make`, in configuration files, on the command line, on a server and in MCP.

```python
import streetloom
from streetloom import plugins

@plugins.scenario                                            # named after the function
def slow_truck(world, rng):
    world.car(ahead=25 + 10 * rng.random(), speed=4, kind="truck")

@plugins.reward("smooth")
def smooth(ego, flags):
    return ego[:, 11] - 0.1 * abs(ego[:, 4]) - 20.0 * ((flags & 47) != 0)

@plugins.sensor("speed_limit")                               # becomes obs["speed_limit"]
def speed_limit(env, obs):
    return obs["ego"][:, 8:9]

env = streetloom.make(scenario="slow_truck", reward="smooth", sensors=["speed_limit", "imu", "bev"], cameras=None, device="cpu")
obs = env.reset(seed=0)
print(obs["speed_limit"].shape, obs["imu"].shape, obs["bev"].shape)
env.close()
```

## Kinds

Kind What it is scenario called as f(world, rng) whenever a world starts reward called as f(ego, flags) after every step, returns one number for each world sensor called as f(env, obs), returns an array with one entry for each world network called as f(pictures) with (n, 3, h, w) in [-1, 1], returns the same rig a dict of settings for make(): cameras, lidar, radar map the path of an OpenDRIVE or OpenStreetMap file task a streetloom.tasks.Task: a goal, a time limit and how to check it

## Built-in ones

| Name | Kind | What it gives |
|---|---|---|
| `bev` | sensor | the scene from above, 256 x 256 pixels and 40 m each way |
| `imu` | sensor | forward and left acceleration and yaw rate, without noise |
| `inertial`, `gnss`, `wheels` | sensor | the same with the errors of real devices, see [Motion and position](vehicle-sensors) |
| `default` | reward | metres of progress, less for leaving the lane, running a red light and crashing |
| `progress` | reward | metres of progress and the price of a crash, nothing else |
| `comfort` | reward | as default, and less for hard braking and fast bends |
| `lawful` | reward | as default, and metres gained above the speed limit count against the car |
| `natural`, `cityscapes`, `vistas` | network | see [Neural rendering](neural-rendering) |

![The "bev" sensor: lanes, vehicles in blue, people in red, the own car in white.](bev.webp)

## A rig or a map

```python
plugins.register("rig", "stereo", dict(cameras=[dict(x=1.6, y=.3, label="left"), dict(x=1.6, y=-.3, label="right")]))
env = streetloom.make(rig="stereo", width=320, height=180, device="cpu")
env.close()
```

```python notest
plugins.register("map", "campus", "/data/campus.xodr")       # then: streetloom render campus.jpg --map campus
```

## Share them as a package

Name a module in the entry points of your package. Everybody who installs it has your plugins, without importing anything.

```toml title="pyproject.toml"
[project]
name = "my-streetloom-plugins"
version = "0.1"
dependencies = ["streetloom"]

[project.entry-points."streetloom.plugins"]
my_plugins = "my_package.plugins"
```

```python title="my_package/plugins.py"
from streetloom import plugins

@plugins.scenario
def foggy_bus_stop(world, rng):
    bus = world.car(ahead=35, speed=0, kind="bus")
    world.person(world.point(38, -4), to=world.point(38, 5), pace=1.6)
```

For modules without a package, use the environment variable `STREETLOOM_PLUGINS=my_module,other_module`, or `plugins = ["my_module"]` in a [configuration file](configuration).

::: warning
Loading a plugin runs its code with your rights. Install only plugins that you trust.
:::

## When one does not load

A broken installed plugin does not stop the others. You get a warning, and `plugins.failed` holds the reason. Two plugins with the same name are an error, unless the second is registered with `replace=True`.

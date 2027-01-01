"""Plugins: give a scenario, reward, sensor, network, camera rig or map a name, and use it by that name everywhere: in `make`, configuration files, the command line, the server and MCP.

    from streetloom import plugins

    @plugins.scenario                                       # named after the function
    def slow_truck(world, rng): world.car(ahead=25, speed=4, kind="truck")

    @plugins.reward("smooth")
    def smooth(ego, flags): return ego[:, 11] - .1 * abs(ego[:, 4])

    @plugins.sensor("speed_limit")                          # obs["speed_limit"]
    def speed_limit(env, obs): return obs["ego"][:, 8:9]

    env = streetloom.make(scenario="slow_truck", reward="smooth", sensors=["speed_limit"])

A package offers its plugins to everybody who installs it with an entry point in its pyproject.toml, which names a module that registers them, or a function to call:

    [project.entry-points."streetloom.plugins"]
    my_plugins = "my_package.streetloom_plugins"

Modules can also be named in the environment variable STREETLOOM_PLUGINS (separated by commas) or under `plugins` in a configuration file. Loading a plugin runs its code: use only those you trust.
"""
import difflib, importlib, os, warnings
import numpy as np

KINDS = {"scenario": "called as f(world, rng) whenever a world starts", "reward": "called as f(ego, flags) after every step, returns one number for each world", "sensor": "called as f(env, obs), returns an array with one entry for each world",
         "network": "called as f(pictures) with (n, 3, h, w) in [-1, 1], returns the same", "rig": "a dict of settings for make(): cameras, lidar, radar", "map": "the path of an OpenDRIVE or OpenStreetMap file", "task": "a streetloom.tasks.Task: a goal, a time limit and how to check it"}
GROUP = "streetloom.plugins"
_own = {k: {} for k in KINDS}; _loaded = False; failed = {}   # failed: plugins that could not be loaded, and why

def register(kind, name, value, replace=False):
    """Gives `value` a name. `kind`: one of KINDS."""
    if kind not in KINDS: raise ValueError(f"unknown kind of plugin {kind!r}; choose from {tuple(KINDS)}")
    if not isinstance(name, str) or not name: raise ValueError("a plugin needs a name")
    if kind in ("scenario", "reward", "sensor", "network") and not callable(value): raise TypeError(f"a {kind} is a function, {KINDS[kind]}")
    if kind == "rig" and not isinstance(value, dict): raise TypeError("a rig is a dict")
    if kind == "task": from .tasks import Task; value = value if isinstance(value, Task) else (_ for _ in ()).throw(TypeError("a task is a streetloom.tasks.Task"))
    if not replace and (name in _own[kind] or name in _builtin(kind)): raise ValueError(f"there is already a {kind} called {name!r}; replace=True puts this one in its place")
    _own[kind][name] = value; return value
def unregister(kind, name): _own[kind].pop(name, None)

def _marks(kind):
    def mark(name=None, replace=False):
        if callable(name): return register(kind, name.__name__, name)
        return lambda f: register(kind, name or f.__name__, f, replace)
    mark.__name__ = kind; mark.__doc__ = f"Registers a {kind}: {KINDS[kind]}. Use as @{kind} or @{kind}('name')."; return mark
scenario, reward, sensor, network = (_marks(k) for k in ("scenario", "reward", "sensor", "network"))

def _progress(ego, flags): return ego[:, 11] - 20. * ((flags & 47) != 0)
def _comfort(ego, flags): return ego[:, 11] - .05 * np.abs(ego[:, 6]) - .02 * ego[:, 4] ** 2 - .02 * (ego[:, 3] * ego[:, 12]) ** 2 - 20. * ((flags & 47) != 0) - 5. * ((flags & 16) != 0)
def _lawful(ego, flags): return ego[:, 11] - 2. * np.maximum(ego[:, 11], 0) * np.maximum(1 - ego[:, 8] / np.maximum(ego[:, 3], .1), 0) - .05 * np.abs(ego[:, 6]) - 20. * ((flags & 47) != 0) - 5. * ((flags & 16) != 0)       # metres gained by speeding count twice against
def _bev(env, obs):
    """Seen from above, 256 x 256 pixels and 40 m each way, forward is up: lanes, vehicles in blue, people in red, the car itself in white."""
    from .control import _fill, lane_plan
    o = obs["objects"]; o = o.cpu().numpy() if hasattr(o, "cpu") else o; out = []; s = 256 / 80.
    for w in range(env.worlds):
        p = lane_plan(env.lanes(w, 60.), 256, 40.)
        for kind, x, y, yaw, _, l, b, there in [*o[w].tolist(), [0, 0, 0, 0, 0, 4.6, 1.9, 1]]:
            if not there: continue
            c, n = np.cos(yaw), np.sin(yaw); q = np.array([[a * l / 2 * c - d * b / 2 * n + x, a * l / 2 * n + d * b / 2 * c + y] for a, d in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
            _fill(p, np.stack([128 - q[:, 1] * s, 128 - q[:, 0] * s], -1)[None], {0: (255, 255, 255), 1: (70, 130, 240), 2: (240, 80, 70)}[int(kind)])
        out.append(p)
    return np.stack(out)
def _imu(env, obs):
    """Forward and left acceleration in m/s² and yaw rate in rad/s, without noise."""
    e = obs["ego"]; v = [e[:, 4], e[:, 3] * e[:, 12], e[:, 12]]
    if hasattr(e, "cpu"): import torch; return torch.stack(v, 1)
    return np.stack(v, 1)

def _builtin(kind):
    if kind == "scenario": from . import scenario as s; return {**{f.__name__: f for f in s.ALL}, "all": s.pick(), "accidents": s.pick(*s.ACCIDENTS), "surprises": s.pick(*s.SURPRISES)}
    if kind == "reward": return {"default": None, "progress": _progress, "comfort": _comfort, "lawful": _lawful}
    if kind == "sensor": from .sensors import Gnss, Inertial, Wheels; return {"bev": _bev, "imu": _imu, "inertial": Inertial(), "gnss": Gnss(), "wheels": Wheels()}
    if kind == "network": from .neural import WEIGHTS; return dict(WEIGHTS)
    if kind == "rig": from .rigs import RIGS; return {k: None for k in RIGS}
    if kind == "task": from .tasks import TASKS; return dict(TASKS)
    if kind == "map": from .assets import maps; return maps()
def load(*modules):
    """Loads all installed plugins once, those named in STREETLOOM_PLUGINS, and `modules`. A broken installed plugin only warns; see `failed`."""
    global _loaded
    for m in modules: importlib.import_module(m)
    if _loaded: return
    _loaded = True
    from importlib import metadata
    try: found = list(metadata.entry_points(group=GROUP))
    except TypeError: found = list(metadata.entry_points().get(GROUP, ()))   # Python before 3.10
    jobs = [(e.name, e.load) for e in found] + [(m, lambda m=m: importlib.import_module(m)) for m in map(str.strip, os.environ.get("STREETLOOM_PLUGINS", "").split(",")) if m]
    for name, get in jobs:
        try:
            v = get()
            if callable(v): v()
        except Exception as e: failed[name] = e; warnings.warn(f"the streetloom plugin {name!r} could not be loaded: {type(e).__name__}: {e}")
def names(kind):
    """The names to choose from, those that come with streetloom first."""
    load(); return tuple(dict.fromkeys([*_builtin(kind), *_own[kind]]))
def get(kind, name):
    load(); own, given = _own[kind], _builtin(kind)
    if name in own: return own[name]
    if name in given: return given[name]
    raise ValueError(unknown(kind, name, names(kind)))
def catalog():
    """Everything that can be given by name, for menus and for programs that choose by themselves."""
    from . import IMAGES, LIDARS, RADARS, WEATHER; from .dataset import FORMATS; from .scenario import KINDS as CARS; from .hard import CASES
    return {**{k: list(names(k)) for k in KINDS}, "map": ["city", *names("map")], "weather": [*WEATHER, "random"], "lidar": list(LIDARS), "radar": list(RADARS), "outputs": list(IMAGES), "cameras": ["surround", "front"], "dataset_formats": list(FORMATS), "hard_cases": list(CASES), "vehicles": list(CARS)}
def unknown(what, name, choices):
    """A message for a name that does not exist."""
    near = difflib.get_close_matches(str(name), list(map(str, choices)), 1); return f"unknown {what} {name!r}" + (f"; did you mean {near[0]!r}?" if near else "") + f" Choose from {', '.join(map(str, choices))}" if near else f"unknown {what} {name!r}; choose from {', '.join(map(str, choices))}"

def _scenario(v):
    """None, a function, a name, or a list of either, of which each start draws one."""
    if v is None or callable(v): return v
    if isinstance(v, str): return get("scenario", v)
    from .scenario import pick
    return pick(*(_scenario(f) for f in v)) if len(v) else None
def _reward(v): return get("reward", v) if isinstance(v, str) else v
def _sensors(v):
    if not v: return {}
    if isinstance(v, dict): bad = [k for k, f in v.items() if not callable(f)]; out = dict(v)
    else: bad = []; out = {n: get("sensor", n) for n in ((v,) if isinstance(v, str) else v)}
    if bad: raise TypeError(f"the sensor {bad[0]!r} is not a function")
    from . import IMAGES
    taken = [k for k in out if k in (*IMAGES, "neural", "lidar", "lidar_tag", "radar", "radar_tag", "voxel", "voxel_instance", "event_times", "ego", "route", "objects")]
    if taken: raise ValueError(f"the observation {taken[0]!r} already exists; give the sensor another name")
    return out

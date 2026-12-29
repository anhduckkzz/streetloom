"""Configuration files: a whole run in one file that can be kept, compared and shared. TOML, JSON or YAML.

    streetloom init run.toml                                # writes an example with comments
    streetloom run run.toml --set env.weather=rain

    c = streetloom.config.load("run.toml", {"env.worlds": 4})
    env = c.make()

[env] takes everything that `streetloom.make` takes. Functions are given by name, see `streetloom.plugins`. [run] says how long to drive, [dataset] what to write.
"""
import inspect, json, os
from . import plugins

RUN = dict(seed=0, steps=None, policy=None)                 # policy: "module:function", called as f(obs), returns actions; None lets the built-in driver drive
DATASET = dict(folder=None, formats=("coco",), frames=100, every=10, scene=20, val=.2, min_pixels=30, max_distance=150., image="jpg", quality=95, questions=6, lanes=None, name="")
EXAMPLE = '''# streetloom run run.toml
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
'''

def _known():
    from . import Env
    return [k for k in inspect.signature(Env.__init__).parameters if k != "self"] + ["rig", "rig_scale"]
def _read(path):
    kind = os.path.splitext(path)[1].lower()
    if kind == ".json":
        with open(path, encoding="utf8") as f: return json.load(f)
    if kind in (".yaml", ".yml"):
        try: import yaml
        except ImportError: raise ImportError("YAML files need PyYAML: pip install pyyaml") from None
        with open(path, encoding="utf8") as f: return yaml.safe_load(f) or {}
    if kind == ".toml":
        try: import tomllib
        except ImportError:
            try: import tomli as tomllib
            except ImportError: raise ImportError("TOML files need Python 3.11, or: pip install tomli") from None
        with open(path, "rb") as f: return tomllib.load(f)
    raise ValueError(f"{path}: a configuration is a .toml, .json or .yaml file")
def value(text):
    """What was typed after --set: a number, true, a list, else the text itself."""
    try: return json.loads(text)
    except ValueError: return text

class Config:
    """`env`, `run` and `dataset`: dicts, checked. `dataset` is None if nothing is to be written."""
    def __init__(self, data):
        if not isinstance(data, dict): raise ValueError("a configuration is a table")
        self._check("", data, ("plugins", "env", "run", "dataset"), "part"); plugins.load(*data.get("plugins", ())); self.plugins = list(data.get("plugins", ()))
        for part in ("env", "run", "dataset"):
            if not isinstance(data.get(part, {}), dict): raise ValueError(f"[{part}] must be a table")
        self.env = dict(data.get("env", {})); self.run = {**RUN, **data.get("run", {})}; self.dataset = {**DATASET, **data["dataset"]} if "dataset" in data else None
        self._check("env", self.env, _known(), "setting"); self._check("run", self.run, RUN, "setting")
        if self.dataset is not None:
            self._check("dataset", self.dataset, DATASET, "setting")
            if not self.dataset["folder"]: raise ValueError("[dataset] needs a folder")
    @staticmethod
    def _check(where, given, known, what):
        for k in given:
            if k not in known: raise ValueError((f"[{where}]: " if where else "") + plugins.unknown(what, k, known))
    def make(self, **more):
        """The Env."""
        from . import make; return make(**{**self.env, **more})
    def to_dict(self): return {"plugins": self.plugins, "env": self.env, "run": self.run, **({"dataset": self.dataset} if self.dataset is not None else {})}

def load(source, changes=None):
    """A Config from a file or a dict. `changes`: {"env.worlds": 4, ...}."""
    data = json.loads(json.dumps(source)) if isinstance(source, dict) else _read(os.fspath(source))
    for k, v in (changes or {}).items():
        *path, last = k.split("."); at = data
        if not path: raise ValueError(f"{k!r}: name the part too, as in env.{k}")
        for p in path:
            at = at.setdefault(p, {})
            if not isinstance(at, dict): raise ValueError(f"{k!r}: {p!r} is not a table")
        at[last] = v
    return Config(data)
def policy(text):
    import importlib
    if text is None: return None
    m, _, f = text.partition(":")
    if not f: raise ValueError("policy is written as module:function")
    return getattr(importlib.import_module(m), f)
def run(c, say=print):
    """Drives as the configuration says, and writes the dataset if it asks for one. Returns a summary."""
    import numpy as np
    act = policy(c.run["policy"]); d = c.dataset; more = {}
    if d is not None:
        from .dataset import OUTPUTS, Dataset
        have = c.env.get("outputs"); more = dict(device="cpu", max_steps=d["scene"] * d["every"], outputs=tuple(dict.fromkeys([*(have or ()), "rgb", "boxes"])) if have else OUTPUTS)
    steps = c.run["steps"] or (d["frames"] * d["every"] if d is not None else 1000); total = dict(steps=0, crashes=0, red_lights=0, metres=0.)
    with c.make(**more) as env:
        data = Dataset(d["folder"], env, **{k: v for k, v in d.items() if k not in ("folder", "frames", "scene")}) if d is not None else None
        try:
            obs = env.reset(seed=c.run["seed"])
            for i in range(steps):
                a = act(obs) if act else None; obs, _, end, _, info = data.step(a, images=act is not None) if data else env.step(a)
                total["steps"] += env.worlds; total["crashes"] += int(np.asarray(end.cpu() if hasattr(end, "cpu") else end).sum()); total["red_lights"] += int((info["flags"] & 16 > 0).sum()); total["metres"] += float(info["ego_before_reset"][:, 11].sum())
                if say and (i + 1) % max(steps // 10, 1) == 0: say(f"{i + 1} of {steps} steps, {total['metres'] / 1000:.2f} km, {total['crashes']} crashes")
        finally:
            if data: data.close()
    return total

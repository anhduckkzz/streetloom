"""The simulator as a set of functions with names, descriptions and JSON Schemas: what a language model, an agent or any other program calls. Every way in offers the same ones: this module in Python, `streetloom mcp` over the
Model Context Protocol, `streetloom api` over HTTP with an OpenAPI description, and `streetloom call` on the command line.

    s = streetloom.tools.Session()                                   # one world, or Session(env) for a simulator that your program has already
    s.start(map="region", weather="rain", seed=4)                    # as methods ...
    s.call("drive", {"seconds": 2, "speed": 8})                      # ... or by name, with arguments as JSON, which are checked

    streetloom.tools.schemas("anthropic")                            # the list of tools for the Claude API; "openai", "mcp" too

A tool of your own: write a function whose first argument is the session and mark it with `@streetloom.tools.tool("group")`. It is then there in all of these ways.
"""
import base64, copy, difflib, functools, inspect, json, math, os, threading, typing
from typing import Any, Dict, List, Optional, Union
import numpy as np
from . import pilot
from .branching import ENDS, EVENTS, _gaps, _numpy
from .scenario import FALLEN, KINDS, LIGHT_COLORS, PLACED, WRECK

INSTRUCTIONS = """Streetloom is a driving simulator that is operated through tools. Call `options` for the names of maps, weather, scenarios and vehicles, then `start`, or `start_task` for a task with a goal and a score.
Time stands still between calls. It only passes in `drive` and `follow_path`. The same seed and the same calls give the same result.
See: `describe` (numbers), `road` (lanes, turns, lights ahead), `find_actors`, `look` (a picture), `events` (what happened, who was hit).
Drive, from high to low level: `go_to` and `set_driver` tell the built-in driver where and how to drive, then `drive`; `follow_path` follows points of yours; `drive` with speed, throttle or steering is driving by hand.
Change the world: `place`, `command`, `set_light`, `set_weather`, `stage`. Compare: `what_if`, `remember`, `go_back`. Many calls in one: `batch`.
Distances are metres, ahead of the car and to its left (negative: behind, right). Speeds are m/s, steering is -1 (right) to 1 (left)."""
GROUPS = dict(world="Start, stop and look up names", time="Let time pass, go back, compare futures", see="What is there and what happened", ego="Tell the car where and how to drive", change="Change the world around the car",
              task="Tasks with a goal and a score", data="Datasets, maps, labels and failures, written into one folder")

class Picture:
    """A picture that a tool returns: `array` (height, width, 3)."""
    def __init__(self, array): self.array = np.ascontiguousarray(array)
    def jpeg(self, quality=88):
        import io
        from PIL import Image
        b = io.BytesIO(); Image.fromarray(self.array).save(b, "JPEG", quality=quality); return b.getvalue()
    def to_json(self): return dict(type="image", media_type="image/jpeg", width=self.array.shape[1], height=self.array.shape[0], data=base64.b64encode(self.jpeg()).decode())
    def __repr__(self): return f"<Picture {self.array.shape[1]} x {self.array.shape[0]}>"

def to_json(v):
    """A result as plain JSON values; pictures as base64."""
    if isinstance(v, Picture): return v.to_json()
    if isinstance(v, dict): return {str(k): to_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [to_json(x) for x in v]
    if isinstance(v, np.ndarray): return to_json(v.tolist())
    if isinstance(v, np.generic): v = v.item()
    return None if isinstance(v, float) and not math.isfinite(v) else v

# ---- what a tool is
def _schema(t):
    """JSON Schema of a type."""
    if t is Any: return {}
    plain = {str: "string", int: "integer", float: "number", bool: "boolean"}
    if t in plain: return {"type": plain[t]}
    if t is type(None): return {"type": "null"}
    o, a = typing.get_origin(t), typing.get_args(t)
    if o is Union: return {"anyOf": [_schema(x) for x in a]} if len(a) != 2 or type(None) not in a else {**_schema(a[0]), "type": [_schema(a[0])["type"], "null"]} if "type" in _schema(a[0]) else _schema(a[0])
    if o in (list, List): return {"type": "array", "items": _schema(a[0])}
    if o in (dict, Dict): return {"type": "object", "additionalProperties": _schema(a[1]) or True}
    if t in (dict, list): return {"type": "object" if t is dict else "array"}
    raise TypeError(f"a tool cannot take {t}")
def _fits(v, s):
    """`v` as the schema `s` wants it; raises ValueError."""
    if not s: return v
    if "anyOf" in s:
        for o in s["anyOf"]:
            try: return _fits(v, o)
            except ValueError: pass
        raise ValueError("does not fit")
    kinds = s["type"] if isinstance(s["type"], list) else [s["type"]]
    if v is None and "null" in kinds: return None
    k = kinds[0]; number = isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))
    if k == "number" and number and math.isfinite(v): v = float(v)
    elif k == "integer" and number and float(v).is_integer(): v = int(v)
    elif k == "string" and isinstance(v, str) or k == "boolean" and isinstance(v, (bool, np.bool_)): pass
    elif k == "array" and isinstance(v, str) and (s.get("items") or {}).get("type") == "string": v = [_fits(v, s["items"])]      # models often leave out the brackets round a single name
    elif k == "array" and isinstance(v, (list, tuple, np.ndarray)): v = [_fits(x, s.get("items")) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    elif k == "object" and isinstance(v, dict): m = s.get("additionalProperties"); v = {str(a): _fits(b, m if isinstance(m, dict) else None) for a, b in v.items()}
    else: raise ValueError(f"must be {' or '.join(dict(array='a list', object='an object', integer='a whole number', number='a number', string='a text', boolean='true or false', null='null')[x] for x in kinds)}, not {v if isinstance(v, float) else json.dumps(to_json(v))[:80]}")
    if "enum" in s and v not in s["enum"]: near = difflib.get_close_matches(str(v), s["enum"], 1); raise ValueError(f"must be one of {', '.join(map(str, s['enum']))}, not {v!r}" + (f"; did you mean {near[0]!r}?" if near else ""))
    return v

class Tool:
    """`name`, `about`, `group`, `schema` (of the arguments), `reads` (it changes nothing) and `f(session, **arguments)`."""
    def __init__(self, f, group, reads, notes, choices):
        self.name, self.f, self.group, self.reads = f.__name__, f, group, reads; self.about = " ".join(inspect.cleandoc(f.__doc__ or "").split()); hints = typing.get_type_hints(f); p = list(inspect.signature(f).parameters.values())[1:]
        if not self.about: raise ValueError(f"the tool {self.name} needs a docstring: it is what a model reads")
        self.parameters = p; self.hints = {q.name: hints.get(q.name, Any) for q in p}; self.returns = hints.get("return", Any); rows = {}
        for q in p: rows[q.name] = {**_schema(self.hints[q.name]), **({"description": notes[q.name]} if q.name in notes else {}), **({"enum": list(choices[q.name])} if q.name in choices else {}), **({} if q.default is q.empty or q.default is None else {"default": q.default})}
        unknown = [n for n in (*notes, *choices) if n not in rows]
        if unknown: raise ValueError(f"{self.name} has no argument {unknown[0]!r}")
        need = [q.name for q in p if q.default is q.empty]; self.schema = {"type": "object", "properties": rows, **({"required": need} if need else {}), "additionalProperties": False}
    def check(self, given):
        """The arguments, checked; the error says what to change."""
        if given is not None and not isinstance(given, dict): raise ValueError(f"{self.name}: the arguments are an object")
        given = dict(given or {}); out = {}; rows = self.schema["properties"]
        for k, v in given.items():
            if k not in rows: near = difflib.get_close_matches(k, rows, 1); raise ValueError(f"{self.name} has no argument {k!r}" + (f"; did you mean {near[0]!r}?" if near else f"; it takes {', '.join(rows) or 'none'}"))
            try: out[k] = _fits(v, rows[k])
            except ValueError as e: raise ValueError(f"{self.name}: {k} {e}") from None
            if k == "seed" and out[k] < 0: raise ValueError(f"{self.name}: seed must be 0 or more, not {out[k]}")
        for k in self.schema.get("required", ()):
            if k not in out: raise ValueError(f"{self.name} needs {k!r}" + (f": {rows[k]['description']}" if "description" in rows[k] else ""))
        return out

TOOLS = {}
def tool(group, reads=False, choices=None, **notes):
    """Makes a function a tool of `group`. Its docstring and type hints are what callers see; `notes` describe single arguments and `choices` lists what they may be."""
    def mark(f): t = Tool(f, group, reads, notes, choices or {}); TOOLS[t.name] = t; return f
    return mark
def chosen(groups=None, only=None):
    """The tools of some groups (see GROUPS) or with some names; all unless given."""
    groups = [groups] if isinstance(groups, str) else groups
    for g in groups or ():
        if g not in {t.group for t in TOOLS.values()}: from .plugins import unknown; raise ValueError(unknown("group of tools", g, sorted({t.group for t in TOOLS.values()})))
    return [t for t in TOOLS.values() if (not groups or t.group in groups) and (not only or t.name in only)]
def schemas(style="anthropic", groups=None, only=None):
    """The tools as a language model wants them. `style`: "anthropic" (Messages API), "openai" (Chat Completions), "openai-responses" or "mcp"."""
    make = {"anthropic": lambda t: dict(name=t.name, description=t.about, input_schema=t.schema), "openai": lambda t: dict(type="function", function=dict(name=t.name, description=t.about, parameters=t.schema)),
            "openai-responses": lambda t: dict(type="function", name=t.name, description=t.about, parameters=t.schema), "mcp": lambda t: dict(name=t.name, description=t.about, inputSchema=t.schema)}
    if style not in make: raise ValueError(f"style is one of {', '.join(make)}")
    return copy.deepcopy([make[style](t) for t in chosen(groups, only)])

_NUM = (type(None), float, int); _STATE = ("names", "log", "goal", "task", "_flags", "_touch", "_off", "_lane", "_wrecks", "_metres", "manual")
class Session:
    """One world and everything a caller said about it. Each tool is also a method: `s.drive(seconds=2)`. Several threads may use one session; their calls wait for each other.
    `env`: a simulator of yours to work in, its world 0; your own steps and the tools then act on the same world. `folder`: where files are written."""
    def __init__(self, env=None, folder=None):
        if isinstance(env, (str, os.PathLike)): env, folder = None, env
        self.lock = threading.RLock(); self.folder = os.path.abspath(folder or os.environ.get("STREETLOOM_DATA") or "streetloom_data"); self.env = env; self.obs = None; self._own = env is None; self.calls = []; self._running = []; self._fresh({}); self.moments = {}
        if env is not None:
            if not hasattr(env, "_advance"): raise TypeError("a session works in a simulator of this machine, as streetloom.make gives it")
            self.obs = env._look(); self._calm()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
    def __getattr__(self, name):
        if name in TOOLS: return functools.partial(self._run, TOOLS[name])
        raise AttributeError(f"a session has no {name!r}")
    def _run(self, t, *a, **k):
        names = [q.name for q in t.parameters]
        if len(a) > len(names): raise TypeError(f"{t.name} takes at most {len(names)} arguments")
        return self.call(t.name, {**dict(zip(names, a)), **k})
    def call(self, name, arguments=None):
        """Runs a tool by name. Arguments are checked first. Mistakes raise ValueError with a text that says what to do instead."""
        if name not in TOOLS: near = difflib.get_close_matches(str(name), TOOLS, 1); raise ValueError(f"there is no tool {name!r}" + (f"; did you mean {near[0]!r}?" if near else f"; there are {', '.join(TOOLS)}"))
        t = TOOLS[name]; k = t.check(arguments)
        with self.lock:
            self._running.append(name)
            try: r = t.f(self, **k)
            finally: self._running.pop()
            if not t.reads and name != "batch" and set(self._running) <= {"batch"} and t.group != "data":
                if name in ("start", "start_task"): self.calls = []
                self.calls.append(dict(tool=name, arguments=copy.deepcopy(k)))
            return r
    def close(self):
        with self.lock:
            if self.env and self._own: self.env.close()
            self.env = self.obs = None; self.moments = {}; self._fresh({})
    # ---- helpers of the tools
    def need(self):
        if self.env is None: raise ValueError("no world is running: call start first")
        return self.env
    @property
    def world(self): return self.need().world(0)
    def _fresh(self, settings): self.settings = settings; self.names = {}; self.log = []; self.goal = None; self.task = None; self._flags = 0; self._touch = set(); self._off = False; self._lane = None; self._wrecks = set(); self._metres = 0.; self.manual = False
    def _calm(self): w = self.world; w._stale = True; self._lane = int(w.ego.lane); self._wrecks = {i for i, r in enumerate(w.actors) if r[0] == 1 and int(r[15]) & WRECK or r[0] == 2 and int(r[15]) & FALLEN}
    def begin(self, **settings):
        """Starts a world; `settings` as for `streetloom.make`, and `seed`. The simulator that is there is used again if only the seed, weather or scenario differ, which takes moments instead of seconds."""
        from . import make, plugins
        if not self._own: raise ValueError("this session works in a simulator that belongs to a program: it cannot start another")
        seed = settings.pop("seed", 0); free = ("weather", "scenario"); same = lambda k: {a: b for a, b in k.items() if a not in free}
        if self.env is not None and same(self._made) == same(settings):
            env = self.env; story = plugins._scenario(settings.get("scenario")); env._weather_ids(settings.get("weather", "clear")); self.moments = {}; env.weather = settings.get("weather", "clear"); env.scenario = story
            if env.worn() and not env.worn_paint: env.set_paint(0.)
        else: self.close(); self.env = make(**{**dict(device="cpu", auto_reset=False, max_steps=10 ** 9), **settings})
        self._made = dict(settings); self._fresh({**settings, "seed": seed}); self.obs = self.env.reset(seed=seed); self._calm()
    def _vectors(self):
        """The numbers of the present, without new pictures."""
        env = self.env
        if hasattr(env, "_ego"): env._ok(env._lib.ls_state(env._h, env._ego.ctypes.data, env._route.ctypes.data, env._objects.ctypes.data, env._scratch.ctypes.data)); self.obs.update({n: env._cuda.torch.from_numpy(a).to(env.device) if env._cuda else a.copy() for n, a in (("ego", env._ego), ("route", env._route), ("objects", env._objects))})
    def refresh(self): self.obs = self.need()._look()
    def label(self, number): return next((n for n, k in self.names.items() if k == number), None)
    def place_of(self, x, y):
        """Metres ahead of the car and to its left of a place."""
        w = self.world; e = w.ego; d = self.env.map._wrap(np.array([x - e.x, y - e.y])); c, s = math.cos(e.yaw), math.sin(e.yaw); return float(d[0] * c + d[1] * s), float(d[1] * c - d[0] * s)
    def actor(self, who):
        """The actor with an id or a name."""
        w = self.world; n = self.names.get(who, who)
        if str(n).lower() in ("ego", "me", "0", "own"): return w.ego
        a = next((x for x in [*w.cars(), *w.people()] if str(x.number) == str(n)), None)
        if a is None: raise ValueError(f"nobody here is called {who!r}; find_actors tells who is there" + (f", and these have names: {', '.join(self.names)}" if self.names else ""))
        return a
    def row(self, a, full=False):
        w = self.world; n = self.label(a.number); s = int(a.state)
        r = dict(id=int(a.number), kind=("child" if a.kind == 2 and a.type >= 8 and full else "person" if a.kind == 2 else KINDS[int(a.type)]), ahead=round(a.ahead, 1), left=round(a.left, 1), speed=round(a.speed, 1), heading_degrees=round(math.degrees(math.remainder(a.yaw - w.ego.yaw, 2 * math.pi))))
        if n: r["name"] = n
        if s & FALLEN and a.kind == 2: r["fallen"] = True
        if s & WRECK and a.kind == 1: r["crashed"] = True
        if full: r.update(distance=round(a.distance, 1), size=[round(float(v), 2) for v in (a.length, a.width, a.height)]); r.update(dict(lane=int(a.lane), brake_lights=bool(int(a.lamps) & 1), indicator="left" if int(a.lamps) & 2 else "right" if int(a.lamps) & 4 else None) if a.kind == 1 else {})
        return r
    def note(self, event, **more): e = dict(seconds=round(self.world.seconds, 2), event=event, **more); self.log.append(e); return e
    def advance(self, act=None, images=True):
        """One step. Returns the new events and whether the drive is over. `act`: [throttle, steering] or None for the built-in driver."""
        env, w = self.need(), self.world; before = w.actors.copy(); first = len(self.log); a = np.full((env.worlds, 2), np.nan, np.float32); a[0] = np.nan if act is None else act; self.manual = act is not None
        obs, _, crash, over, info = env.step(a, images=images); self.obs = obs; flags = int(info["flags"][0]); ego = info["ego_before_reset"][0]; self._metres += float(ego[11]); w._stale = True; rows = w.actors; new = flags & ~self._flags; self._flags = flags
        if self.manual and (l := env.map.lanes.get(int(rows[0, 16]))) and l["junction"] is None and abs(float(ego[6])) > l["width"] / 2 and not (crash[0] or over[0]) and w.ego.find_lane():
            w._stale = True; rows = w.actors; self._vectors(); ego = self.obs["ego"][0]
            if self.goal and not self.goal.get("arrived"):
                try: w.ego.drive_to(*self.goal["at"])
                except ValueError: pass      # no way from here; the car may still get there by hand
        if flags & 3:
            e = rows[0]; d = np.where(rows[1:, 0] > 0, _gaps(e[2], e[3], e[5], e[10], e[11], rows[1:, 2], rows[1:, 3], rows[1:, 5], rows[1:, 10], rows[1:, 11]), np.inf); near = [int(i) + 1 for i in np.flatnonzero(d < .25)] or ([int(d.argmin()) + 1] if len(d) else [])
            for i in near:
                if i in self._touch: continue
                p, q = before[0], before[i]; v = math.hypot(p[8] * math.cos(p[5]) - q[8] * math.cos(q[5]), p[8] * math.sin(p[5]) - q[8] * math.sin(q[5])); x, y = self.place_of(rows[i, 2], rows[i, 3]); person = q[0] == 2 or KINDS[int(q[13])].startswith(("cycl", "motorb", "scooter"))
                self.note("hit_person" if person else "hit_vehicle", id=i, kind="person" if q[0] == 2 else KINDS[int(q[13])], **({"name": self.label(i)} if self.label(i) else {}), impact_speed=round(v, 1), side="left" if abs(y) > abs(x) * .6 and y > 0 else "right" if abs(y) > abs(x) * .6 else "front" if x > 0 else "rear")
            self._touch |= set(near)
        else: self._touch = set()
        for k, n in enumerate(EVENTS):
            if k > 1 and new >> k & 1: self.note(n, **({"speed": round(float(ego[3]), 1)} if n in ("hit_static", "red_light") else {}))
        for i in np.flatnonzero((rows[:, 0] == 1) & (rows[:, 15].astype(int) & WRECK > 0) | (rows[:, 0] == 2) & (rows[:, 15].astype(int) & FALLEN > 0)):
            if i and i not in self._wrecks: self._wrecks.add(i); self.note("other_fell" if rows[i, 0] == 2 else "other_crashed", id=int(i), kind="person" if rows[i, 0] == 2 else KINDS[int(rows[i, 13])])
        lane = int(rows[0, 16])
        if lane != self._lane:
            l = env.map.lanes.get(self._lane); side = next((s for s in ("left", "right") if l and l[s] and l[s]["lane"] == lane), None)
            if side: self.note("changed_lane", side=side, allowed=bool(l[side]["change"]), into_oncoming=not l[side]["same_direction"])
            self._lane = lane
        l = env.map.lanes.get(lane); off = bool(l and l["junction"] is None and abs(float(ego[6])) > l["width"] / 2)
        if off and not self._off: self.note("left_lane", side="left" if ego[6] > 0 else "right")
        self._off = off
        if self.goal and not self.goal.get("arrived"):
            x, y = self.place_of(*self.goal["at"])
            if math.hypot(x, y) < self.goal["within"]: self.goal["arrived"] = True; self.note("arrived")
        over = bool(crash[0] or over[0])
        if self.task: self.task.step(self, flags, float(ego[11])); over |= bool(self.task.result)
        return self.log[first:], over
    def gear(self, back):
        """Changes between forward and reverse; while the car still rolls, the action that stops it."""
        e = self.world.ego; now = bool(e.reverse)
        if now == back: return None
        if abs(float(self.obs["ego"][0][3])) > .25: return [1. if now else -1., 0.]
        e.reverse = back; return None
    def go(self, seconds, act, until=(), done=None):
        """Steps until the time is over, something in `until` happens or `done()` holds. `act()` gives the action of each step."""
        env = self.need(); n = max(round(seconds / env.dt), 1); start = self._metres; first = len(self.log); why = None; still = 0
        for i in range(n):
            new, over = self.advance(act(), images=i == n - 1); v = float(self.obs["ego"][0][3]); names = {e["event"] for e in new}; still = still + 1 if abs(v) < .05 else 0
            hit = next((u for u in until if u in names or u == "any_event" and names or u == "crash" and names & set(EVENTS[:3]) or u == "stopped" and still > 2 or u == "moving" and v > .5), None); why = hit or ("crash" if over and self._flags & 7 else "task_over" if self.task and self.task.result else next((n for k, n in enumerate(EVENTS) if self._flags >> k & 1), "over") if over else "done" if done and done() else None)
            if why: break
        if i < n - 1: self.refresh()
        out = dict(drove_seconds=round((i + 1) * env.dt, 2), drove_metres=round(self._metres - start, 1), events=[dict(e, after_seconds=round(e["seconds"] - (self.world.seconds - (i + 1) * env.dt), 2)) for e in self.log[first:]], crashed=bool(self._flags & ENDS), stopped_because=why or "time")
        if self.task: out["task"] = self.task.numbers()
        return out
    def path(self, name):
        """Files stay inside one folder."""
        p = os.path.abspath(os.path.join(self.folder, name))
        try: inside = os.path.commonpath([p, self.folder]) == self.folder and p != self.folder
        except ValueError: inside = False
        if not inside: raise ValueError("files have a plain name, they lie inside " + self.folder)
        return p

def _span(seconds, most=120):
    if not 0 < seconds <= most: raise ValueError(f"seconds is more than 0 and at most {most} at a time")
def _clip(v): return min(max(v, -1.), 1.)
SPARE = 16      # vehicles and people that a world has room for at least
SKIES = ("clear", "morning", "cloudy", "sunset", "mist", "night")

# ---- world
@tool("world", reads=True)
def options(s) -> dict:
    """The names to choose from: maps, weather, scenarios, tasks, sensor rigs, vehicles, dataset formats."""
    from .hard import CASES; from .plugins import catalog, get; c = catalog(); return {**{k: c[k] for k in ("map", "weather", "scenario", "rig", "vehicles", "dataset_formats", "cameras")}, "tasks": {n: get("task", n).about for n in c["task"]}, "hard_cases": {k: v.about for k, v in CASES.items()}}
@tool("world", map="a name from `options`, or the path of an .xodr or .osm file", scenario="a surprise or accident to set up; empty for ordinary traffic", cameras="front, surround (6 cameras), or none for numbers only, which is fastest", rig="the sensors of a known dataset instead of `cameras`",
      vehicles="0 to 200", pedestrians="0 to 200", width="64 to 1920", height="64 to 1200", choices=dict(cameras=("front", "surround", "none")))
def start(s, map: str = "city", weather: str = "clear", scenario: str = "", seed: int = 0, cameras: str = "front", rig: str = "", vehicles: int = 60, pedestrians: int = 60, width: int = 960, height: int = 540) -> dict:
    """Starts a new world and ends the one before."""
    if not (64 <= width <= 1920 and 64 <= height <= 1200): raise ValueError("pictures are 64 x 64 to 1920 x 1200 pixels")
    if not (0 <= vehicles <= 200 and 0 <= pedestrians <= 200): raise ValueError("0 to 200 vehicles and pedestrians")
    view = dict(rig=rig) if rig else dict(cameras=None if cameras == "none" else cameras, width=width, height=height)
    if rig or cameras != "none": view["outputs"] = ("rgb", "depth", "semantic", "instance")
    s.begin(map=map, weather=weather, scenario=scenario or None, vehicles=max(vehicles, SPARE), pedestrians=max(pedestrians, SPARE), seed=seed, **view); s.settings.update(vehicles=vehicles, pedestrians=pedestrians); w = s.world
    for most, all in ((vehicles, w.cars()), (pedestrians, w.people())):      # an emptier world still has room for what is placed later
        if most < SPARE: [a.hide() for a in [a for a in all if not int(a.state) & PLACED][max(most, 0):]]
    s.refresh(); return s.describe()
@tool("world", reads=True)
def status(s) -> dict:
    """Whether a world is running, how it was started, the seconds since, remembered moments, names given, the destination and the task."""
    if s.env is None: return dict(running=False)
    return dict(running=True, settings={k: v for k, v in s.settings.items() if isinstance(v, (str, *_NUM))}, seconds=round(s.world.seconds, 2), metres=round(s._metres, 1), moments=list(s.moments), names=dict(s.names), destination=dict(zip(("ahead", "left"), (round(v, 1) for v in s.place_of(*s.goal["at"]))), arrived=bool(s.goal.get("arrived"))) if s.goal else None, task=s.task.numbers() if s.task else None, events=len(s.log))
@tool("world")
def stop(s) -> str:
    """Ends the running world and frees the GPU."""
    if not s._own: raise ValueError("this world belongs to a program, which ends it")
    s.close(); return "stopped"
@tool("world", calls='such as [{"tool": "place", "arguments": {"kind": "bus", "ahead": 40}}, {"tool": "drive", "arguments": {"seconds": 2}}]', stop_at_error="leave out the rest after a mistake")
def batch(s, calls: List[dict], stop_at_error: bool = True) -> Any:
    """Runs many tools one after the other in a single call, at most 200, and returns the result or the error of each. Time only passes in those that let it pass, so everything before is there at once."""
    if not 1 <= len(calls) <= 200: raise ValueError("1 to 200 calls")
    out = []
    for c in calls:
        n = c.get("tool") or c.get("name")
        try:
            if n == "batch": raise ValueError("a batch cannot hold another")
            if set(c) - {"tool", "name", "arguments"}: raise ValueError('a call is {"tool": name, "arguments": {...}}')
            out.append(dict(tool=n, ok=True, result=s.call(n, c.get("arguments"))))
        except (ValueError, TypeError, RuntimeError, OSError, ImportError) as e:
            out.append(dict(tool=n, ok=False, error=str(e)))
            if stop_at_error: break
    return dict(done=sum(r["ok"] for r in out), left_out=len(calls) - len(out), results=out)
@tool("world", reads=True, save_as="also write them to this file, for `streetloom call --file`")
def history(s, save_as: str = "") -> dict:
    """All calls since the start that changed something, in a form that `batch` takes: running them again repeats the whole session exactly."""
    out = dict(calls=copy.deepcopy(s.calls))
    if save_as:
        p = s.path(save_as if save_as.endswith(".json") else save_as + ".json"); os.makedirs(os.path.dirname(p), exist_ok=True); out["file"] = p
        with open(p, "w", encoding="utf8") as f: json.dump(s.calls, f, indent=1)
    return out

# ---- time
@tool("time", seconds="up to 120", throttle="-1 full brake to 1 full throttle", steering="-1 right to 1 left", speed="hold this speed in m/s; the pedals are worked for you", reverse="drive backwards, up to 4 m/s: throttle and speed then push backwards. The car stops first to change",
      until='stop early at one of these: "stopped", "moving", "crash", "arrived", "any_event", or the name of an event, such as "red_light", "changed_lane", "left_lane"')
def drive(s, seconds: float = 1.0, throttle: Optional[float] = None, steering: Optional[float] = None, speed: Optional[float] = None, reverse: bool = False, until: Optional[List[str]] = None) -> dict:
    """Lets time pass, and stops early at a crash. With `throttle`, `speed` or `steering` you drive and they are held; without them the built-in driver does, as `go_to` and `set_driver` told it. Returns what happened and the new situation."""
    _span(seconds); s.need(); hand = reverse or not (throttle is None and steering is None and speed is None); known = {"stopped", "moving", "crash", "arrived", "any_event", "changed_lane", "left_lane", "other_crashed", "other_fell", *EVENTS}
    if throttle is not None and speed is not None: raise ValueError("give either throttle or speed")
    if speed is not None and not 0 <= speed <= 70: raise ValueError("speed is 0 to 70 m/s")
    for u in until or ():
        if u not in known: raise ValueError(f"until: unknown event {u!r}; choose from {', '.join(sorted(known))}")
    def act():
        stopping = s.gear(reverse)
        if stopping: return stopping
        if not hand: return None
        v = float(s.obs["ego"][0][3]); t = throttle or 0. if speed is None else pilot.pedal(speed, abs(v)); return [_clip(-t if reverse else t), _clip(steering or 0.)]
    return {**s.go(seconds, act, until or ()), **s.describe()}
@tool("time", points="[[ahead, left], ...] in metres from where the car is now, nearest first", speed="m/s", stop="brake so as to stand at the last point")
def follow_path(s, points: List[List[float]], speed: float = 8.0, stop: bool = False, seconds: float = 30.0) -> dict:
    """Drives along a path of yours: steers and works the pedals to pass through the points, and ends at the last one, at a crash or after `seconds`. For planners and models that think in waypoints."""
    _span(seconds)
    if not 1 <= len(points) <= 1000 or any(len(p) != 2 for p in points): raise ValueError("points is a list of 1 to 1000 pairs [ahead, left]")
    if not 0 < speed <= 70: raise ValueError("speed is above 0 and at most 70 m/s")
    w = s.world; line = np.array([[0., 0.], *points]); line = line[np.concatenate([[True], np.hypot(*np.diff(line, axis=0).T) > 1e-3])]
    if len(line) < 2: raise ValueError("the points all lie at the car")
    at = np.array([w.point(*p) for p in line]); total = pilot.along(line)[-1]; worst = [0.]
    def local(): d = s.env.map._wrap(at - (w.ego.x, w.ego.y)); c, n = math.cos(w.ego.yaw), math.sin(w.ego.yaw); return np.stack([d[:, 0] * c + d[:, 1] * n, d[:, 1] * c - d[:, 0] * n], 1)
    def act():
        stopping = s.gear(False)
        if stopping: return stopping
        q = local(); worst[0] = max(worst[0], pilot.nearest(q)[1]); return pilot.track(q, _numpy(s.obs["ego"])[:1], speed=speed, stop=stop)[0]
    def done(): left = total - pilot.nearest(local())[0]; return left < 1.5 and abs(w.ego.speed) < .1 if stop else left < .5
    r = s.go(seconds, act, (), done); end = local()[-1]; return {**r, "reached_end": r["stopped_because"] == "done", "metres_from_end": round(float(np.hypot(*end)), 1), "largest_distance_from_path": round(worst[0], 2), **s.describe()}
@tool("time", reads=True, options='name -> [throttle, steering] to hold, a list of such pairs for each step of 0.05 s, or null for the built-in driver, such as {"brake": [-1, 0], "swerve left": [0, 0.3], "as usual": null}')
def what_if(s, options: Dict[str, Any], seconds: float = 4.0) -> dict:
    """Tries several ways to go on from now and tells how each ends; the world itself stays where it is."""
    env = s.need()
    if not 0 < seconds <= 60 or not 1 <= len(options) <= 32: raise ValueError("1 to 32 options, for at most 60 seconds")
    for n, o in options.items():
        try: a = None if o is None else np.asarray(o, float)
        except (ValueError, TypeError): a = np.zeros(0)
        if a is not None and (a.shape != (2,) and (a.ndim != 2 or a.shape[1:] != (2,) or not len(a)) or not (np.abs(a) <= 1).all()): raise ValueError(f"{n}: give [throttle, steering], each from -1 to 1, a list of such pairs, or null for the built-in driver")
    return dict(outcomes=[o.numbers() for o in env.what_if(options, seconds)])
@tool("time")
def remember(s, name: str) -> dict:
    """Keeps this moment under a name, to come back to it with go_back. A new `start` forgets all."""
    env = s.need()
    if len(s.moments) >= 200 and name not in s.moments: raise ValueError("200 moments are kept already: use a name again")
    s.moments[name] = env.save(), copy.deepcopy({k: getattr(s, k) for k in _STATE}); return dict(remembered=name, seconds=round(s.world.seconds, 2), all=list(s.moments))
@tool("time")
def go_back(s, name: str) -> dict:
    """Returns to a remembered moment, as if nothing had happened since, and describes it."""
    env = s.need()
    if name not in s.moments: raise ValueError(f"no moment is called {name!r}; there are: {', '.join(s.moments) or 'none, call remember first'}")
    m, state = s.moments[name]; s.obs = env.restore(m); [setattr(s, k, v) for k, v in copy.deepcopy(state).items()]; return s.describe()

# ---- see
@tool("see", reads=True, nearest="how many others to list")
def describe(s, nearest: int = 12) -> dict:
    """The situation as numbers: the own car, the traffic light, and the nearest vehicles and people with their ids."""
    env = s.need(); w = s.world; o = [float(v) for v in s.obs["ego"][0]]; close = sorted([*w.cars(), *w.people()], key=lambda a: a.distance)[:min(max(nearest, 0), 100)]; x0, y0 = w.origin; e = w.ego
    car = dict(speed=round(o[3], 2), speed_limit=round(o[8], 1), off_lane_centre=round(o[6], 2), heading_error_degrees=round(math.degrees(o[7]), 1), traffic_light=("none", *LIGHT_COLORS)[int(o[9])], **({"stop_line_ahead": round(o[10], 1)} if o[9] else {}), x=round(e.x - x0, 1), y=round(e.y - y0, 1), heading_degrees=round(math.degrees(e.yaw), 1), lane=int(e.lane))
    return dict(seconds=round(w.seconds, 2), car=car, nearby=[s.row(a) for a in close], cameras=[c["label"] or f"cam{i}" for i, c in enumerate(env.camera_list)])
@tool("see", reads=True, camera="its number or name", kind="map is a plan from above", view="camera: from the car; behind and above: from outside", choices=dict(kind=("rgb", "depth", "semantic", "instance", "edges", "map"), view=("camera", "behind", "above")))
def look(s, camera: str = "0", kind: str = "rgb", view: str = "camera") -> Picture:
    """A picture of now: what a camera of the car sees, or the car and its surroundings from outside."""
    from .cli import paint
    env = s.need(); labels = [c["label"] or f"cam{i}" for i, c in enumerate(env.camera_list)]
    if kind == "map": from .plugins import _bev; return Picture(_bev(env, s.obs)[0])
    if not labels: raise ValueError('there is no camera: start with cameras="front", or use kind="map"')
    if camera not in labels and not camera.isdigit(): raise ValueError(f"no camera {camera!r}; there are {labels}")
    k = labels.index(camera) if camera in labels else int(camera)
    if not 0 <= k < len(labels): raise ValueError(f"there are cameras 0 to {len(labels) - 1}")
    name = "rgb" if kind == "edges" else kind
    if name not in s.obs: raise ValueError(f"this world was started without {name}")
    if view == "camera": v = s.obs[name]
    else:
        w = s.world; e = w.ego; k = 0; back, up, to = (9., 4., 8.) if view == "behind" else (14., 26., 8.); env.fly_to((*w.point(-back), e.z + up), at=(*w.point(to), e.z + .5))
        env.show_own_car()
        try: v = env.look()[name]; v = [_numpy(p).copy() for p in v] if isinstance(v, list) else _numpy(v).copy()
        finally: env.fly_to(); env.show_own_car(getattr(env, "own_car", False)); s.refresh()
    return Picture(paint(kind, _numpy(v[k][0] if isinstance(v, list) else v[0, k])))
@tool("see", reads=True, choices=dict(kind=("any", "vehicle", "two_wheeler", "person", "child")), kind="what to look for", within="metres", where="only those ahead, behind, to the left or right of the car, or in its lane", moving="only moving (true) or standing (false)", who="one id or name instead")
def find_actors(s, kind: str = "any", within: float = 80.0, where: str = "", moving: Optional[bool] = None, who: str = "", most: int = 30) -> dict:
    """Vehicles and people with everything known about them: place, size, speed, lane, lamps. Nearest first."""
    w = s.world; spots = dict(ahead=lambda a: a.ahead > 0, behind=lambda a: a.ahead < 0, left=lambda a: a.left > 1, right=lambda a: a.left < -1, same_lane=lambda a: a.kind == 1 and int(a.lane) == int(w.ego.lane))
    if where and where not in spots: raise ValueError(f"where is one of {', '.join(spots)}")
    if who: return dict(found=1, actors=[s.row(s.actor(who), True)])
    two = lambda a: a.kind == 1 and KINDS[int(a.type)].startswith(("cycl", "motorb", "scooter")); fits = dict(any=lambda a: True, vehicle=lambda a: a.kind == 1 and not two(a), two_wheeler=two, person=lambda a: a.kind == 2, child=lambda a: a.kind == 2 and a.type >= 8)[kind]
    r = sorted((a for a in [*w.cars(), *w.people()] if a.distance <= within and fits(a) and (not where or spots[where](a)) and (moving is None or (abs(a.speed) > .2) == moving)), key=lambda a: a.distance); return dict(found=len(r), actors=[s.row(a, True) for a in r[:min(max(most, 0), 200)]])
def _ways(s):
    """The lanes that lead to the next junction, the metres to its stop line, and the ways through: (turn, the lane after it, the rule)."""
    m = s.env.map; e = s.world.ego; l = m.lanes.get(int(e.lane)); far = -e.s; seen = []
    while l and l["junction"] is None and len(seen) < 12:
        seen.append(l["id"]); ahead = far + (l["stop"] if l["stop"] is not None else pilot.along(l["points"])[-1]); turns = [m.lanes[n] for n in l["next"] if m.lanes[n]["junction"] is not None]
        if turns: return seen, ahead, [(t["turn"], n, t["rule"]) for t in turns for n in t["next"][:1]]
        far += pilot.along(l["points"])[-1]; l = m.lanes.get(l["next"][0]) if l["next"] else None
    return seen, None, []
def _ahead_on(s, lane):
    """A place on a lane to drive to: 40 m ahead of the car if the lane runs beside it, else near its start."""
    p = s.env.map.lanes[lane]["points"]; q = np.array([s.place_of(*v[:2]) for v in p]); i = int(np.hypot(*q.T).argmin())
    if abs(q[i, 1]) > 8 or abs(q[i, 0]) > 4 or q[-1, 0] < 2: return _into(s, lane)
    at = pilot.along(p); d = min(at[i] + 40., at[-1]); return [float(np.interp(d, at, p[:, k])) for k in (0, 1)]
def _next_to(s, at):
    """1 or -1 if a place ahead lies on the lane to the left or right of the car's own, in the same direction, and one may change there; else 0."""
    m = s.env.map; l = m.lanes.get(int(s.world.ego.lane)); off = lambda k: float(np.hypot(*m._wrap(m.lanes[k]["points"][:, :2] - np.asarray(at)).T).min())
    if l is None or s.place_of(*at)[0] < 5: return 0
    own = off(l["id"]); return next((d for d, k in ((1, "left"), (-1, "right")) if l[k] and l[k]["same_direction"] and l[k]["change"] and off(l[k]["lane"]) < min(own, 2.5)), 0)
def _into(s, lane, metres=20.): p = s.env.map.lanes[lane]["points"]; at = pilot.along(p); d = min(metres, at[-1] / 2); return [float(np.interp(d, at, p[:, k])) for k in (0, 1)]
@tool("see", reads=True)
def road(s) -> dict:
    """The road around the car: its lane, the lanes beside it and whether one may change, the next junction with the turns it allows and where they lead, the rule there, the next traffic light and its colour, crossings and signs ahead."""
    env = s.need(); m = env.map; w = s.world; e = w.ego; l = m.lanes.get(int(e.lane))
    if l is None: raise ValueError("the car is on no lane")
    side = lambda k: None if not l[k] else dict(lane=l[k]["lane"], same_direction=bool(l[k]["same_direction"]), may_change=bool(l[k]["change"])); spot = lambda p: dict(zip(("ahead", "left"), (round(v, 1) for v in s.place_of(*p)))); lanes, far, ways = _ways(s); light = w.light_ahead()
    near = m.around(e, 80.); ahead = lambda rows, key: sorted((r for r in ((round(float(key(x)[0]), 1), round(float(key(x)[1]), 1), x) for x in rows) if 0 < r[0] < 80 and abs(r[1]) < 12), key=lambda r: r[0])
    return dict(lane=dict(id=l["id"], width=round(l["width"], 2), speed_limit=round(l["speed_limit"], 1), in_junction=l["junction"] is not None), left=side("left"), right=side("right"),
                junction=None if far is None else dict(stop_line_ahead=round(far, 1), turns=[dict(turn=t, rule=r, leads_to_lane=n, at=spot(_into(s, n))) for t, n, r in ways]), traffic_light=None if light is None else dict(id=light, color=w.light(light), set_by_hand=bool(w.lights_set)),
                crossings_ahead=sorted({a for a, _, c in ahead(near["crossings"], lambda c: c["points"].mean(0)) if set(c["lanes"]) & set(lanes)}), signs_ahead=[dict(type=x["type"], ahead=a, left=b) for a, b, x in ahead(near["signs"], lambda g: g["point"])[:8]])
@tool("see", reads=True, since="seconds since the start", kind="only events of this name")
def events(s, since: float = 0.0, kind: str = "") -> dict:
    """What has happened since the start: crashes with whom, how fast and on which side, red lights run, lanes changed or left, leaving the road, arriving, and crashes of others."""
    s.need(); r = [e for e in s.log if e["seconds"] >= since and (not kind or e["event"] == kind)]; return dict(found=len(r), events=r[-200:])

# ---- ego
@tool("ego", ahead="metres ahead of the car; with `left`", lane="the number of a lane from `road`", x="map coordinates, as in `describe`; with `y`", turn="left, right or straight at the next junction", within="metres at which it counts as arrived")
def go_to(s, ahead: Optional[float] = None, left: Optional[float] = None, lane: Optional[int] = None, x: Optional[float] = None, y: Optional[float] = None, turn: str = "", within: float = 6.0) -> dict:
    """Gives the car a destination: a place, a lane, or a turn at the next junction. The built-in driver finds the way and follows it in `drive`; the event "arrived" says when it is there. It then drives on. A place or lane beside the car makes it change lanes."""
    env = s.need(); w = s.world; given = [ahead is not None, lane is not None, x is not None and y is not None, bool(turn)]
    if sum(given) != 1: raise ValueError("give one of: `ahead` (and `left`), `lane`, `x` and `y`, or `turn`")
    if not within > 0: raise ValueError("within is more than 0")
    if turn:
        ways = [n for t, n, _ in _ways(s)[2] if t == turn]
        if not ways: raise ValueError(f"one cannot go {turn} from this lane; it allows: {', '.join(t for t, _, _ in _ways(s)[2]) or 'nothing, there is no junction ahead'}")
        lane = ways[0]
    if lane is not None:
        if lane not in env.map.lanes: raise ValueError(f"there is no lane {lane}")
        at = _ahead_on(s, lane)
    elif ahead is not None: at = list(w.point(ahead, left or 0.))
    else: at = [x + w.origin[0], y + w.origin[1]]
    moved = 0.; side = _next_to(s, at)
    try: w.ego.change_lane(side) if side else w.ego.drive_to(*at)
    except ValueError as e:      # not on a lane: the nearest one will do
        if "no lane" not in str(e): raise
        m = env.map; d, near = min(((float(np.hypot(*m._wrap(l["points"][:, :2] - at).T).min()), l) for l in m.lanes.values() if l["junction"] is None), key=lambda r: r[0])
        if d > 60: raise ValueError(f"there is no road there; the nearest is {d:.0f} m away") from None
        q = near["points"]; i = int(np.hypot(*m._wrap(q[:, :2] - at).T).argmin()); at = [float(v) for v in q[min(max(i, 1), len(q) - 2), :2]]; moved = d; w.ego.drive_to(*at)
    s._vectors(); s.goal = dict(at=at, within=within); a, b = s.place_of(*at); return dict(ahead=round(a, 1), left=round(b, 1), straight_line_metres=round(math.hypot(a, b), 1), **({"moved_to_nearest_lane": round(moved, 1)} if moved else {}))
STYLES = dict(cautious=dict(briskness=.7, gap=2., room=3., change_lanes=False), normal=dict(briskness=.85, gap=1.15, room=2., change_lanes=True), aggressive=dict(briskness=1.2, gap=.6, room=1.2, change_lanes=True))
@tool("ego", style="sets all of the following at once", max_speed="m/s; 0 stops the car", speed_share="share of the speed limit it drives at, 0.05 to 3", gap_seconds="kept to the car ahead", gap_metres="kept to the car ahead when standing", change_lanes="whether it overtakes on its own",
      choices=dict(style=("", *STYLES)))
def set_driver(s, style: str = "", max_speed: Optional[float] = None, speed_share: Optional[float] = None, gap_seconds: Optional[float] = None, gap_metres: Optional[float] = None, change_lanes: Optional[bool] = None, ignore_lights: Optional[bool] = None, ignore_signs: Optional[bool] = None, ignore_vehicles: Optional[bool] = None, ignore_people: Optional[bool] = None) -> dict:
    """Tells the built-in driver how to drive the car from now on. What is left out stays as it is. style="normal" undoes everything."""
    k = dict(STYLES[style]) if style else {}
    if style: k.update(max_speed=math.inf, braking=2.6, ignore_lights=0., ignore_signs=0., ignore_cars=0., ignore_people=0.)
    k.update({a: float(b) for a, b in dict(max_speed=max_speed, briskness=speed_share, gap=gap_seconds, room=gap_metres, change_lanes=change_lanes, ignore_lights=ignore_lights, ignore_signs=ignore_signs, ignore_cars=ignore_vehicles, ignore_people=ignore_people).items() if b is not None})
    if not k: raise ValueError("say what to change")
    s.world.ego.tune(**k); return dict(done={a: b for a, b in k.items() if b != math.inf})

# ---- change
@tool("change", wet="0 to 1", rain="0 to 1", fog="density per metre; 0.02 is thick", night="0 to 1", choices=dict(sky=SKIES))
def set_weather(s, sky: str = "clear", wet: float = 0.0, rain: float = 0.0, fog: float = 0.0, night: float = 0.0) -> str:
    """Changes the weather at once."""
    s.need().set_weather(sky, wet, rain, fog, night); s.refresh(); return "done"
@tool("change", kind='a vehicle from `options`, "person" or "child"', name="to speak of it later")
def place(s, kind: str, ahead: float, left: float = 0.0, speed: float = 0.0, name: str = "") -> dict:
    """Puts a vehicle or a person somewhere relative to the car. Vehicles take the nearest lane and then drive like the rest of the traffic; people stand until commanded."""
    w = s.world
    if kind in ("person", "child"): a = w.person(w.point(ahead, left), who="child" if kind == "child" else "adult")
    elif kind not in KINDS: from .plugins import unknown; raise ValueError(unknown("kind", kind, (*KINDS, "person", "child")))
    else: a = w.car(at=w.point(ahead, left), speed=speed, kind=kind) if abs(left) > .5 else w.car(ahead=ahead, speed=speed, kind=kind)
    if name: s.names[name] = a.number
    s.refresh(); return dict(id=int(a.number), ahead=round(a.ahead, 1), left=round(a.left, 1))
@tool("change", who='an id, a name, or "ego" for the own car under the built-in driver', value="see the action", ahead="with `left`: where to, metres from the own car",
      action="vehicles: brake (value: m/s²), go, speed (value: at most m/s), lane_left, lane_right, drive_to (ahead, left), ignore_red, fall (two-wheelers), remove. People: walk (value: m/s; ahead, left: where to), stop, fall, remove")
def command(s, who: str, action: str, value: Optional[float] = None, ahead: Optional[float] = None, left: Optional[float] = None) -> dict:
    """Tells a vehicle or person what to do. It takes effect when time passes."""
    w = s.world; a = s.actor(who); to = w.point(ahead, left or 0.) if ahead is not None else None
    car = dict(brake=lambda: a.brake(6. if value is None else value), go=lambda: a.go_on(), speed=lambda: a.tune(max_speed=float(value or 0.)), lane_left=lambda: a.change_lane(1), lane_right=lambda: a.change_lane(-1), drive_to=lambda: a.drive_to(*to), ignore_red=lambda: a.tune(ignore_lights=1.))
    other = dict(fall=lambda: a.fall(), remove=lambda: a.hide()); can = car if a.number == 0 else {**car, **other} if a.kind == 1 else dict(walk=lambda: a.walk(1.4 if value is None else value, to), stop=lambda: a.walk(0.), **other)
    if action not in can: raise ValueError(f"{'the own car' if a.number == 0 else 'people' if a.kind == 2 else 'vehicles'} can: {', '.join(can)}")
    if action == "drive_to" and to is None: raise ValueError("drive_to needs `ahead` and `left`")
    n = int(a.number); can[action]()
    if action == "remove": s.names = {k: v for k, v in s.names.items() if v != n}; s.refresh()
    return dict(done=action, id=n)
@tool("change", light="its id from `road`; the next one ahead unless given", choices=dict(color=(*LIGHT_COLORS, "auto")), color="auto: by the clock again")
def set_light(s, color: str, light: Optional[int] = None) -> dict:
    """Sets a traffic light, and with it all that belong to the same direction; the crossing roads turn red for a green one. It stays so until set to auto. Everybody obeys it."""
    w = s.world; light = w.light_ahead() if light is None else light
    if light is None: raise ValueError("there is no traffic light at the next junction; `road` tells what is ahead")
    w.set_light(light, None if color == "auto" else color); s.refresh(); return dict(light=light, color=w.light(light))
@tool("change", scenario="a name from `options`")
def stage(s, scenario: str, seed: int = 0) -> dict:
    """Sets up a dangerous situation around the car now, in the running world, such as child_runs_out or cut_in. It happens as time passes."""
    from . import plugins
    w = s.world; f = plugins._scenario(scenario); old = w.actors.copy(); f(w, np.random.default_rng(seed)); w.story = w.story if scenario in ("all", "accidents", "surprises") else scenario; s.refresh(); return dict(staged=w.story, actors=[s.row(s.actor(int(i))) for i in np.flatnonzero((np.abs(w.actors[:, [0, 2, 3, 13]] - old[:, [0, 2, 3, 13]]).max(1) > .01) & (w.actors[:, 0] > 0)) if i])
@tool("change", ahead="middle of the patch", grip="1 dry asphalt, 0.7 wet, 0.3 snow, 0.1 ice")
def slippery(s, ahead: float, left: float = 0.0, radius: float = 5.0, grip: float = 0.15) -> str:
    """Makes a round patch of the road slippery. It cannot be seen in pictures."""
    if not radius > 0 or not grip > 0: raise ValueError("radius and grip are more than 0")
    w = s.world; w.slippery(w.point(ahead, left), radius, grip); return "done"
@tool("change", worn="0 new, 1 nothing left")
def wear_road_paint(s, worn: float) -> str:
    """How much of the paint on the road is gone."""
    s.need().set_paint(worn); s.refresh(); return "done"

# ---- task
@tool("task", task="a name from `options`", map="another map than the task's own", cameras="front, surround, or none for numbers only", choices=dict(cameras=("front", "surround", "none")))
def start_task(s, task: str, seed: int = 0, map: str = "", weather: str = "clear", cameras: str = "front") -> dict:
    """Starts a world with a task: what to achieve, in how many seconds. Then act with any tool that lets time pass. Every `drive` and `follow_path` tells how the task stands, and it ends by itself with a score of 0 to 100."""
    from . import tasks; tasks.begin(s, task, seed, map or None, weather, None if cameras == "none" else cameras); return dict(task=s.task.numbers(), **s.describe())
@tool("task", reads=True)
def task_status(s) -> dict:
    """How the task stands: the goal, seconds left, metres driven, what went wrong, and the result and score once it is over."""
    s.need()
    if not s.task: raise ValueError("there is no task: call start_task")
    return s.task.numbers()

# ---- data
def _made(s, name):
    """The folder of a dataset that is there."""
    p = s.path(name); there = lambda d: os.path.isfile(os.path.join(d, "frames.jsonl"))
    if not there(p): own = sorted(n for n in (os.listdir(s.folder) if os.path.isdir(s.folder) else ()) if there(os.path.join(s.folder, n))); raise ValueError(f"there is no dataset {name!r}; " + (f"there are {', '.join(own[:20])}" if own else "make one with make_dataset first"))
    return p
def _quiet(s):
    if not s._own: raise ValueError("this would end a world that belongs to a program")
    s.close()
@tool("data", name="a folder for it", frames="1 to 2000", case="only frames that are hard in this way, see `options`, hard_cases; it then chooses the weather and scenario")
def make_dataset(s, name: str, frames: int = 50, formats: List[str] = ("coco",), map: str = "city", weather: str = "random", scenario: str = "", seed: int = 0, case: str = "") -> dict:
    """Drives by itself and writes a labelled dataset on this computer. Ends the running world."""
    from . import config, hard
    if not 1 <= frames <= 2000: raise ValueError("1 to 2000 frames")
    p = s.path(name); _quiet(s)
    if case: return dict(folder=p, frames=hard.generate(p, case, frames, tuple(formats), seed=seed, map=map, width=1280, height=720))
    env = dict(map=map, weather=weather, cameras="front"); env.update(dict(scenario=scenario) if scenario else {}); r = config.run(config.load(dict(env=env, run=dict(seed=seed), dataset=dict(folder=p, formats=list(formats), frames=frames))), say=None); return dict(folder=p, frames=frames, **{k: round(v, 1) for k, v in r.items()})
@tool("data", reads=True, classes='such as ["person"]', nearer="metres")
def find_frames(s, name: str, classes: Optional[List[str]] = None, nearer: Optional[float] = None, weather: Optional[str] = None, event: Optional[str] = None, scenario: Optional[str] = None, most: int = 20) -> dict:
    """Searches a dataset made with make_dataset."""
    from .dataset import Frames; r = Frames(_made(s, name)).find(classes, nearer, weather=weather, event=event, scenario=scenario); return dict(found=len(r), files=[x["cameras"][0]["file"] for x in r[:max(most, 0)]])
@tool("data", reads=True, labels="a folder or file beside the dataset, as COCO, YOLO, Pascal VOC or OpenLABEL")
def check_labels(s, name: str, labels: str, least_overlap: float = 0.5) -> dict:
    """Compares labels that somebody else made for the pictures of a dataset with the truth. Gives recall, precision and overlap for each class, and the worst mistakes."""
    from . import quality; p, q = _made(s, name), s.path(labels)
    if not os.path.exists(q): raise ValueError(f"there are no labels at {labels!r}: give the name of a file or folder in {s.folder}")
    r = quality.compare(p, q, least_overlap); return to_json(dict(classes=r.classes, mistakes=[{k: v for k, v in e.items() if v is not None} for e in r.errors[:20]], pictures=r.pictures))
@tool("data", choices=dict(format=("lanelet2", "opendrive", "geojson", "json")))
def export_map(s, name: str, format: str = "lanelet2") -> str:
    """Writes the HD map of the running world on this computer. Returns the file."""
    p = s.path(name) + dict(lanelet2=".osm", opendrive=".xodr", geojson=".geojson", json=".json")[format]; env = s.need(); os.makedirs(os.path.dirname(p), exist_ok=True); return env.map.save(p)
@tool("data", scenarios='"surprises", "accidents", "all", or names', tries="1 to 5000", save_as="a folder for the report")
def find_failures(s, scenarios: List[str] = ("surprises",), tries: int = 200, seconds: float = 12.0, seed: int = 0, weather: str = "clear", map: str = "", save_as: str = "") -> dict:
    """Searches for situations in which the built-in driver crashes, and for the last moment at which it could still have been avoided. Ends the running world. For a driver of your own use `streetloom search --policy` or `streetloom.search.search`."""
    from .search import search
    if not 1 <= tries <= 5000 or not 0 < seconds <= 60: raise ValueError("1 to 5000 tries of at most 60 seconds")
    folder = s.path(save_as) if save_as else None; _quiet(s); r = search(None, scenarios[0] if len(scenarios) == 1 else list(scenarios), tries, seconds, seed=seed, weather=weather, **(dict(map=map) if map else {})); out = dict(tries=r.tries, crashes=r.crashes, by_chance=dict(tries=r.by_chance[0], crashes=r.by_chance[1]), scenarios={k: dict(tries=n, crashes=c) for k, (n, c) in r.scenarios.items()}, failures=[{k: getattr(f, k) for k in ("scenario", "seed", "weather", "event", "seconds", "speed", "avoidable", "way_out")} for f in r.failures])
    if folder: os.makedirs(folder, exist_ok=True); out["report"] = os.path.join(folder, "report.json"); r.save(out["report"])
    return to_json(out)

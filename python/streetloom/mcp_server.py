"""The simulator for AI assistants, over the Model Context Protocol. Needs: pip install mcp

    claude mcp add streetloom -- streetloom mcp                                 # Claude Code
    {"mcpServers": {"streetloom": {"command": "streetloom", "args": ["mcp"]}}}  # most other programs

The assistant can start a world, drive it, look through its cameras, place cars and people, change the weather, and write and search datasets.
"""
import functools, math, os, threading
import numpy as np

INSTRUCTIONS = """Streetloom is a driving simulator. Call `options` for the names of maps, weather, scenarios and vehicles, then `start`. Time only passes in `drive`.
`look` returns what a camera sees; `describe` returns the same situation as numbers. Distances are metres, ahead of the car and to its left (negative: behind, right); speeds are m/s.
`what_if` compares ways to go on from now; `remember` and `go_back` return to a moment. Without throttle and steering the built-in driver follows the road and the rules. The same seed and the same calls give the same result."""

class Session:
    """What the tools work on: one world."""
    def __init__(self, folder=None): self.env = None; self.obs = None; self.lock = threading.RLock(); self.folder = os.path.abspath(folder or os.environ.get("STREETLOOM_DATA") or "streetloom_data"); self.names = {}; self.moments = {}
    def need(self):
        if self.env is None: raise ValueError("no world is running: call start first")
        return self.env
    def start(self, map="city", weather="clear", scenario=None, seed=0, cameras="front", rig=None, vehicles=60, pedestrians=60, width=960, height=540):
        from . import make
        if not (64 <= width <= 1920 and 64 <= height <= 1200): raise ValueError("pictures are 64 x 64 to 1920 x 1200 pixels")
        if not (0 <= vehicles <= 200 and 0 <= pedestrians <= 200): raise ValueError("0 to 200 vehicles and pedestrians")
        view = dict(rig=rig) if rig else dict(cameras=cameras, width=width, height=height); self.stop(); self.env = make(map=map, weather=weather, scenario=scenario, vehicles=vehicles, pedestrians=pedestrians, device="cpu", auto_reset=False, max_steps=10 ** 9, outputs=("rgb", "depth", "semantic", "instance"), **view)
        self.obs = self.env.reset(seed=seed); self.names = {}; self.moments = {}; return self.describe()
    def stop(self):
        if self.env: self.env.close()
        self.env = self.obs = None; self.moments = {}
    def remember(self, name):
        env = self.need()
        if len(self.moments) >= 200 and name not in self.moments: raise ValueError("200 moments are kept already: use a name again")
        self.moments[name] = env.save(), dict(self.names); return dict(remembered=name, seconds=round(env.world(0).seconds, 2), all=list(self.moments))
    def go_back(self, name):
        env = self.need()
        if name not in self.moments: raise ValueError(f"no moment is called {name!r}; there are: {', '.join(self.moments) or 'none, call remember first'}")
        m, names = self.moments[name]; self.obs = env.restore(m); self.names = dict(names); return self.describe()
    def what_if(self, options, seconds=4.):
        env = self.need()
        if not 0 < seconds <= 60 or not 1 <= len(options) <= 32: raise ValueError("1 to 32 options, for at most 60 seconds")
        for n, o in options.items():
            if o is not None and (len(o) != 2 or max(map(abs, o)) > 1): raise ValueError(f"{n}: give [throttle, steering], each from -1 to 1, or null for the built-in driver")
        return dict(outcomes=[o.numbers() for o in env.what_if(options, seconds)])
    def drive(self, seconds=1., throttle=None, steering=None):
        env = self.need()
        if not 0 < seconds <= 120: raise ValueError("drive for more than 0 and at most 120 seconds at a time")
        act = None if throttle is None and steering is None else [[min(max(throttle or 0., -1.), 1.), min(max(steering or 0., -1.), 1.)]]; n = max(round(seconds / env.dt), 1); metres = 0.; seen = []; from .dataset import EVENTS
        for i in range(n):
            o = env.step(act, images=i == n - 1); metres += float(o[4]["ego_before_reset"][0, 11])
            for k, e in enumerate(EVENTS):
                if int(o[4]["flags"][0]) >> k & 1 and e not in (x["event"] for x in seen): seen.append(dict(event=e, after_seconds=round((i + 1) * env.dt, 2)))
            if o[2][0] or o[3][0]:
                if i < n - 1: o = (env._look(), *o[1:])
                break
        self.obs = o[0]; return dict(drove_seconds=round((i + 1) * env.dt, 2), drove_metres=round(metres, 1), events=seen, crashed=bool(o[2][0]), **self.describe())
    def describe(self, nearest=12):
        from .scenario import FALLEN, WRECK, KINDS
        env = self.need(); w = env.world(0); e = dict(zip(("x", "y", "yaw", "speed", "acceleration", "steer", "lateral", "heading_error", "speed_limit", "light", "stop_distance"), map(float, self.obs["ego"][0]))); close = sorted([*w.cars(), *w.people()], key=lambda a: a.distance)[:nearest]; own = {n: k for k, n in self.names.items()}
        what = [dict(id=int(a.number), kind=("person" if a.kind == 2 else KINDS[int(a.type)]), ahead=round(a.ahead, 1), left=round(a.left, 1), speed=round(a.speed, 1), heading_degrees=round(math.degrees(math.remainder(a.yaw - w.ego.yaw, 2 * math.pi))), **({"name": own[a.number]} if a.number in own else {}), **({"fallen": True} if int(a.state) & FALLEN else {}), **({"crashed": True} if int(a.state) & WRECK else {})) for a in close]
        return dict(seconds=round(w.seconds, 2), car=dict(speed=round(e["speed"], 2), speed_limit=round(e["speed_limit"], 1), off_lane_centre=round(e["lateral"], 2), traffic_light=("none", "green", "yellow", "red")[int(e["light"])], **({"stop_line_ahead": round(e["stop_distance"], 1)} if e["light"] else {})), nearby=what, cameras=[c["label"] or f"cam{i}" for i, c in enumerate(env.camera_list)])
    def look(self, camera=0, kind="rgb"):
        from .cli import paint
        env = self.need(); labels = [c["label"] or f"cam{i}" for i, c in enumerate(env.camera_list)]
        if isinstance(camera, str) and not camera.isdigit():
            if camera not in labels: raise ValueError(f"no camera {camera!r}; there are {labels}")
            camera = labels.index(camera)
        camera = int(camera)
        if not 0 <= camera < len(labels): raise ValueError(f"there are cameras 0 to {len(labels) - 1}")
        if kind == "map": from .plugins import _bev; return _bev(env, self.obs)[0]
        v = self.obs["rgb" if kind == "edges" else kind] if kind in ("rgb", "depth", "semantic", "instance", "edges") else None
        if v is None: raise ValueError("kind is rgb, depth, semantic, instance, edges or map")
        return np.ascontiguousarray(paint(kind, v[camera][0] if isinstance(v, list) else v[0, camera]))
    def place(self, kind, ahead, left=0., speed=0., name=None):
        env = self.need(); w = env.world(0)
        if kind in ("person", "child"): a = w.person(w.point(ahead, left), who="child" if kind == "child" else "adult")
        else: a = w.car(at=w.point(ahead, left), speed=speed, kind=kind) if abs(left) > .5 else w.car(ahead=ahead, speed=speed, kind=kind)
        if name: self.names[name] = a.number
        self.obs = env._look(); return dict(id=int(a.number), ahead=round(a.ahead, 1), left=round(a.left, 1))
    def command(self, who, action, value=None, ahead=None, left=None):
        env = self.need(); w = env.world(0); n = self.names.get(who, who); a = next((x for x in [*w.cars(), *w.people()] if str(x.number) == str(n)), None)
        if a is None: raise ValueError(f"nobody here is called {who!r}")
        person = a.kind == 2; to = w.point(ahead, left or 0.) if ahead is not None else None
        car = dict(brake=lambda: a.brake(value or 6.), go=lambda: a.go_on(), speed=lambda: a.tune(max_speed=float(value or 0.)), lane_left=lambda: a.change_lane(1), lane_right=lambda: a.change_lane(-1), drive_to=lambda: a.drive_to(*to), fall=lambda: a.fall(), ignore_red=lambda: a.tune(ignore_lights=1.)); walk = dict(walk=lambda: a.walk(value or 1.4, to), stop=lambda: a.walk(0.), fall=lambda: a.fall()); can = walk if person else car
        if action not in can: raise ValueError(f"{'people' if person else 'vehicles'} can: {', '.join(can)}")
        if action == "drive_to" and to is None: raise ValueError("drive_to needs `ahead` and `left`")
        can[action](); return dict(done=action, id=int(a.number))
    def path(self, name):
        """Datasets stay inside one folder."""
        p = os.path.abspath(os.path.join(self.folder, name))
        if os.path.commonpath([p, self.folder]) != self.folder or p == self.folder: raise ValueError("a dataset has a plain name, it lies inside " + self.folder)
        return p

def build(session=None):
    """The MCP server, for `run()` or to mount in a program of yours."""
    try: from mcp.server.mcpserver import Image, MCPServer as Base; from mcp.server.mcpserver.exceptions import ToolError          # version 2 of the SDK
    except ImportError:
        try: from mcp.server.fastmcp import FastMCP as Base, Image; from mcp.server.fastmcp.exceptions import ToolError
        except ImportError: raise ImportError('MCP needs Python 3.10 or newer and: pip install mcp') from None
    s = session or Session(); m = Base("streetloom", instructions=INSTRUCTIONS)
    def tool(f):
        """Mistakes reach the assistant with their message, so that it can put them right; version 2 of the SDK hides those of other errors."""
        @functools.wraps(f)
        def g(*a, **k):
            try: return f(*a, **k)
            except (ValueError, TypeError, RuntimeError, OSError, ImportError) as e: raise ToolError(str(e)) from e
        return m.tool()(g)
    def picture(a):
        import tempfile
        from .dataset import _save
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "p.jpg"); _save(f, a, 88)
            with open(f, "rb") as o: return Image(data=o.read(), format="jpeg")
    @tool
    def options() -> dict:
        """The names to choose from: maps, weather, scenarios, sensor rigs, vehicles, dataset formats."""
        from .plugins import catalog; c = catalog(); from .hard import CASES; return {**{k: c[k] for k in ("map", "weather", "scenario", "rig", "vehicles", "dataset_formats", "cameras")}, "hard_cases": {k: v.about for k, v in CASES.items()}}
    @tool
    def start(map: str = "city", weather: str = "clear", scenario: str = "", seed: int = 0, cameras: str = "front", rig: str = "", vehicles: int = 60, pedestrians: int = 60, width: int = 960, height: int = 540) -> dict:
        """Starts a new world and ends the one before. `scenario`: a surprise or accident to set up, "" for ordinary traffic. `cameras`: front or surround (6 cameras); `rig`: the sensors of a known dataset instead."""
        with s.lock: return s.start(map, weather, scenario or None, seed, cameras, rig or None, vehicles, pedestrians, width, height)
    @tool
    def drive(seconds: float = 1.0, throttle: float | None = None, steering: float | None = None) -> dict:
        """Lets time pass, and stops early at a crash. With `throttle` (-1 full brake to 1) or `steering` (-1 right to 1 left) you drive and they are held; without both the built-in driver does. Returns what happened and the new situation."""
        with s.lock: return s.drive(seconds, throttle, steering)
    @tool
    def what_if(options: dict[str, list[float] | None], seconds: float = 4.0) -> dict:
        """Tries several ways to go on from now and tells how each ends; the world itself stays where it is. `options`: name -> [throttle, steering] to hold, or null for the built-in driver, such as {"brake": [-1, 0], "swerve left": [0, 0.3], "as usual": null}."""
        with s.lock: return s.what_if(options, seconds)
    @tool
    def remember(name: str) -> dict:
        """Keeps this moment under a name, to come back to it with go_back. A new `start` forgets all."""
        with s.lock: return s.remember(name)
    @tool
    def go_back(name: str) -> dict:
        """Returns to a remembered moment, as if nothing had happened since, and describes it."""
        with s.lock: return s.go_back(name)
    @tool
    def look(camera: str = "0", kind: str = "rgb") -> Image:
        """What a camera sees now. `camera`: its number or name. `kind`: rgb, depth, semantic, instance, edges, or map for a plan from above."""
        with s.lock: return picture(s.look(camera, kind))
    @tool
    def describe(nearest: int = 12) -> dict:
        """The situation as numbers: the own car, the traffic light, and the nearest vehicles and people with their ids."""
        with s.lock: return s.describe(min(max(nearest, 0), 100))
    @tool
    def set_weather(sky: str = "clear", wet: float = 0.0, rain: float = 0.0, fog: float = 0.0, night: float = 0.0) -> str:
        """Changes the weather at once. `sky`: clear, morning, cloudy, sunset, mist, night. wet, rain, night: 0 to 1; fog: density per metre, 0.02 is thick."""
        if sky not in ("clear", "morning", "cloudy", "sunset", "mist", "night"): raise ValueError("sky is clear, morning, cloudy, sunset, mist or night")
        with s.lock: s.need().set_weather(sky, wet, rain, fog, night); s.obs = s.env._look(); return "done"
    @tool
    def place(kind: str, ahead: float, left: float = 0.0, speed: float = 0.0, name: str = "") -> dict:
        """Puts a vehicle (see options), a "person" or a "child" somewhere relative to the car. Vehicles take the nearest lane and then drive like the rest of the traffic; people stand until commanded. `name`: to speak of it later."""
        with s.lock: return s.place(kind, ahead, left, speed, name or None)
    @tool
    def command(who: str, action: str, value: float | None = None, ahead: float | None = None, left: float | None = None) -> dict:
        """Tells a vehicle or person (id or name) what to do. Vehicles: brake (value: m/s²), go, speed (value: at most m/s), lane_left, lane_right, drive_to (ahead, left), ignore_red, fall (cyclists, motorbikes, scooters). People: walk (value: m/s, ahead and left: where to), stop, fall."""
        with s.lock: return s.command(who, action, value, ahead, left)
    @tool
    def make_dataset(name: str, frames: int = 50, formats: list[str] = ["coco"], map: str = "city", weather: str = "random", scenario: str = "", seed: int = 0, case: str = "") -> dict:
        """Drives by itself and writes a labelled dataset on this computer. Ends the running world. At most 2000 frames. `case`: only frames that are hard in this way, such as hidden_person, worn_lines, night, far_light, crowd (see `options`, hard_cases); it then chooses the weather and scenario."""
        from . import config, hard
        if not 1 <= frames <= 2000: raise ValueError("1 to 2000 frames")
        with s.lock:
            p = s.path(name); s.stop()
            if case: return dict(folder=p, frames=hard.generate(p, case, frames, tuple(formats), seed=seed, map=map, width=1280, height=720))
            env = dict(map=map, weather=weather, cameras="front"); env.update(dict(scenario=scenario) if scenario else {})
            r = config.run(config.load(dict(env=env, run=dict(seed=seed), dataset=dict(folder=p, formats=formats, frames=frames))), say=None); return dict(folder=p, frames=frames, **{k: round(v, 1) for k, v in r.items()})
    @tool
    def find_frames(name: str, classes: list[str] | None = None, nearer: float | None = None, weather: str | None = None, event: str | None = None, scenario: str | None = None, most: int = 20) -> dict:
        """Searches a dataset made with make_dataset, for example classes=["person"], nearer=15."""
        from .dataset import Frames
        r = Frames(s.path(name)).find(classes, nearer, weather=weather, event=event, scenario=scenario); return dict(found=len(r), files=[x["cameras"][0]["file"] for x in r[:max(most, 0)]])
    @tool
    def check_labels(name: str, labels: str, least_overlap: float = 0.5) -> dict:
        """Compares labels that somebody else made for the pictures of a dataset with the truth. `labels`: name of a folder or file beside the dataset, as COCO, YOLO, Pascal VOC or OpenLABEL. Gives recall, precision and overlap for each class, and the worst mistakes."""
        from . import quality; r = quality.compare(s.path(name), s.path(labels), least_overlap); return dict(classes={k: {a: None if isinstance(b, float) and b != b else b for a, b in v.items()} for k, v in r.classes.items()}, mistakes=[{k: v for k, v in e.items() if v is not None} for e in r.errors[:20]], pictures=r.pictures)
    @tool
    def export_map(name: str, format: str = "lanelet2") -> str:
        """Writes the HD map of the running world on this computer: lanelet2, opendrive, geojson or json. Returns the file."""
        end = dict(lanelet2=".osm", opendrive=".xodr", geojson=".geojson", json=".json").get(format)
        if not end: raise ValueError("format is lanelet2, opendrive, geojson or json")
        with s.lock: p = s.path(name) + end; os.makedirs(os.path.dirname(p), exist_ok=True); return s.need().map.save(p)
    @tool
    def wear_road_paint(worn: float) -> str:
        """How much of the paint on the road is gone: 0 new, 1 nothing left."""
        with s.lock: s.need().set_paint(worn); s.obs = s.env._look(); return "done"
    @tool
    def stop() -> str:
        """Ends the running world and frees the GPU."""
        with s.lock: s.stop(); return "stopped"
    return m
def main(http=False, port=7078):
    m = build()
    if not http: m.run(); return
    if hasattr(m, "settings") and hasattr(m.settings, "port"): m.settings.port = port; m.run(transport="streamable-http")      # version 1 of the SDK
    else: m.run(transport="streamable-http", port=port)

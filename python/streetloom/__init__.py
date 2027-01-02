"""streetloom: a small driving simulator for learning workloads.

    import streetloom
    env = streetloom.make(worlds=1, cameras="surround", device="cuda")
    obs = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(actions)   # actions: (worlds, 2), acceleration and steering in [-1, 1]
    obs, *_ = env.step()                                            # no actions: the built-in driver takes over

Observations are a dict. Images are views on the simulator's own memory and change with the next step: clone what you keep.
  rgb (worlds, cameras, h, w, 3) uint8     depth (...) float32 metres along the camera axis, 0 = sky
  semantic (...) uint8, see below          instance (...) int32, 0 = sky
  normal (..., 3) int8, 127 = 1: x right, y down, z forward from the camera; sky 0
  flow (..., 2) float32, pixels moved to the right and down since the last step: pixel - flow is where the same point was in the picture before
  events (...) int8, brightness events since the last picture, above 0 brighter    event_times (..., 2) uint8, first and last of them, 1 to 255 over the step (see event_list)
  neural (as rgb), the picture repainted by a network, see streetloom.neural
  boxes (worlds, cameras, max_boxes, 20) float32, what each camera sees, nearest first: see BOX
  With a wide lens, depth is the distance from the camera. With cameras of different sizes the images are lists, one entry (worlds, h, w, ...) for each camera.
  lidar (worlds, beams * steps, 4) x forward, y left, z up, intensity (0 = no return)    lidar_tag (..., 2) semantic, instance
  semantic classes: 1 road, 2 pavement, 3 building, 4 wall, 5 fence or railing, 6 pole, 7 traffic light, 8 sign, 9 vegetation, 10 terrain, 11 sky, 12 person, 13 rider, 14 car, 15 truck, 16 bus, 18 motorcycle, 19 bicycle, 20 street furniture, 21 boat, 23 water, 24 road line, 26 bridge, 28 crash barrier
  radar (worlds, points, 4) velocity away from the radar, azimuth to the left, altitude, distance (0 = no return)    radar_tag (..., 2)
  voxel (worlds, x, y, z) uint8, what is in each cube round the car: 0 nothing, else as in semantic    voxel_instance (...) int32    see streetloom.voxel
  With a list of LiDARs or radars these are lists, one entry for each.
  ego (worlds, 15)  route (worlds, 20, 2)  objects (worlds, 32, 8): see EGO, OBJECT

Names for scenarios, rewards, sensors, networks, rigs and maps, also your own: streetloom.plugins. Files that describe a whole run: streetloom.config. A simulator on another machine: streetloom.connect.
Sensors of known datasets: make(rig="nuscenes"), see RIGS and streetloom.rigs.
Scenarios (placing and steering single cars and people): streetloom.scenario. Recording a drive and playing it back: Env.record, streetloom.Replay.
Images on the CPU too are that memory itself: copy what you want to read after the Env is closed or gone, or Python crashes.
"""
import ctypes as C, os, re, sys
import numpy as np
from . import cameras as _cameras
from .cameras import LENSES, LOOKS, TONES, corners, event_list, project
from . import control, rigs, voxel
from .control import draw_lanes, edges, lane_plan
from .rigs import RIGS, rig

__version__ = "3.2.1"
WEATHER = ("clear", "morning", "cloudy", "sunset", "mist", "night", "rain", "night_rain", "after_rain", "storm")
EGO = ("x", "y", "yaw", "speed", "acceleration", "steer", "lateral", "heading_error", "speed_limit", "light", "stop_distance", "progress", "yaw_rate", "side_speed", "grip")  # light: 0 none, 1 green, 2 yellow, 3 red
ROUTE, OBJECTS = 20, (32, 8)  # shapes in one world: points of the route, objects
OBJECT = ("kind", "x", "y", "yaw", "speed", "length", "width", "valid")  # kind: 1 vehicle, 2 person; ego frame, nearest first
HIT_VEHICLE, HIT_PERSON, HIT_STATIC, OFF_ROAD, RED_LIGHT, OFF_ROUTE, TRIP_END = (1 << i for i in range(7))
SURROUND = [dict(x=1.2, yaw=0), dict(x=.9, y=.5, yaw=55), dict(x=.9, y=-.5, yaw=-55), dict(x=-1.2, yaw=180, fov=110), dict(x=.2, y=.55, yaw=110), dict(x=.2, y=-.55, yaw=-110)]
FRONT = SURROUND[:1]
IMAGES = ("rgb", "depth", "semantic", "instance", "normal", "flow", "events", "boxes")
BOX = ("id", "class", "x0", "y0", "x1", "y1", "pixels", "full_x0", "full_y0", "full_x1", "full_y1", "x", "y", "z", "length", "width", "height", "yaw", "speed", "distance")  # x0 to y1: around the visible pixels; full: around the whole box; x to z: centre, in the car's frame

_LIDAR = dict(beams=64, steps=1024, lower=-25., upper=10., angles=None, fov=360., start=None, range=100., noise=0., drop=0., reach=100., material=False, air=False, sweep=False, aside=None, near=0., divergence=0., returns=1, own_car=False, multipath=False, stray=0., resolution=0., jitter=0., x=0., y=0., z=1.9, yaw=0., pitch=0., roll=0., label=None)
from . import _rangers as _rangers_
from ._rangers import cloud, layout
from ._rangers import REAL as _REAL, REAL_RADAR as _REAL_RADAR
LIDARS = {  # the layout of the beams of some sensors, from their public data sheets; everything realistic is on
    "vlp16": dict(beams=16, steps=1800, lower=-15., upper=15., range=100., reach=60., **{**_REAL, "near": .5}),
    "hdl32": dict(beams=32, steps=2170, lower=-30.67, upper=10.67, range=100., reach=60., **{**_REAL, "divergence": (3., 1.2)}),
    "hdl64": dict(angles=[2. - i / 3 for i in range(32)] + [-8.83 - i / 2 for i in range(32)], steps=2048, range=120., reach=70., **_REAL),
    "os1_128": dict(beams=128, steps=1024, lower=-21.2, upper=21.2, aside=[4.2, 1.4, -1.4, -4.2] * 32, range=120., reach=90., **{**_REAL, "divergence": 3.1}),
    "at128": dict(beams=128, steps=1200, lower=-12.5, upper=12.9, fov=120., range=210., reach=200., x=1.5, z=1.6, **_REAL)}
_RADAR = dict(points=75, fov=30., tall=30., range=100., cone=None, noise=0., drop=0., reach=100., material=False, air=False, near=0., multipath=False, doppler=False, stray=0., resolution=0., x=2.2, y=0., z=.6, yaw=0., pitch=2., roll=0., label=None)
RADARS = {"front": dict(points=300, fov=60., tall=12., range=120., **_REAL_RADAR), "corner": dict(points=200, fov=120., tall=12., range=60., **_REAL_RADAR)}

_VOXELS = dict(x=(-40., 40.), y=(-40., 40.), z=(-1., 5.4), size=.4, own_car=False)

def _rangers(what, plain, named, kind):
    """One dict per sensor with every setting, from None, True, a name, a dict (which may start from a `name`) or a list of those."""
    if what is None or what is False: return []
    out = []
    for k in what if isinstance(what, (list, tuple)) else [what]:
        k = {} if k is True else dict(name=k) if isinstance(k, str) else dict(k); n = k.pop("name", None)
        if n is not None and n not in named: raise ValueError(f"unknown {kind} {n!r}; choose from {tuple(named)}")
        d = {**plain, **(named[n] if n else {}), **({} if not k.pop("real", False) else _REAL if kind == "lidar" else _REAL_RADAR), **k}; bad = [q for q in d if q not in plain]
        if bad: raise ValueError(f"unknown {kind} setting {bad[0]!r}; choose from {tuple(plain)}")
        if kind == "lidar": d["angles"] = [float(a) for a in (d["angles"] if d["angles"] is not None else np.linspace(d["upper"], d["lower"], int(d["beams"])))]; d["beams"] = len(d["angles"]); _rangers_.settle(d); d["start"] = d["fov"] / 2 if d["start"] is None else d["start"]; d["rays"] = d["beams"] * int(d["steps"]) * d["returns"]
        else:
            d["rays"] = int(d["points"]); c = d["cone"] = [(float(a), float(r)) for a, r in d["cone"] or []]
            if any(r <= 0 for _, r in c) or any(b[0] <= a[0] for a, b in zip(c, c[1:])): raise ValueError("cone needs growing angles and ranges above 0")
        if d["rays"] < 1 or d["range"] <= 0: raise ValueError(f"a {kind} needs at least one ray and a range")
        out.append(d)
    return out

PASSES = "shadow_cull shadow_draw cull draw need ao lidar upload shade copy".split()  # as in src/street.rs
QUALITIES = ("light", "fast", "photo")
class _Config(C.Structure): _fields_ = [(n, C.c_uint) for n in "worlds cams w h ss cars people side shadow_res rangers flags vram_mib skip".split()] + [("map_seed", C.c_ulonglong)] + [(n, C.c_float) for n in "dt far lod_px small_px cyclists motorbikes".split()]
class _Buffer(C.Structure): _fields_ = [("host", C.c_void_p), ("bytes", C.c_ulonglong), ("handle", C.c_longlong), ("allocation", C.c_ulonglong)]
class _Info(C.Structure): _fields_ = [("uuid", C.c_ubyte * 16), ("name", C.c_char * 128)] + [(n, C.c_uint) for n in "actors first_actor instances decals".split()] + [("vram", C.c_ulonglong), ("gpu_ms", C.c_double), ("passes", C.c_double * len(PASSES))]

def _library():
    from .assets import library
    l = C.CDLL(library()); l.ls_error.restype = C.c_char_p; l.ls_create.restype = C.c_void_p; l.ls_create.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p] + [C.c_void_p] * 4; l.ls_destroy.argtypes = [C.c_void_p]; l.ls_destroy.restype = None; l.ls_gpu.argtypes = [C.c_char_p]; l.ls_gpu.restype = None
    for f, a in dict(ls_keep=[C.c_uint], ls_put_back=[C.c_uint, C.c_uint], ls_forget=[C.c_uint], ls_reset=[C.c_uint, C.c_ulonglong, C.c_int], ls_weather=[C.c_uint, C.c_void_p], ls_worn=[C.c_uint, C.c_float], ls_wheels=[C.c_uint, C.c_void_p], ls_watch=[C.c_void_p], ls_show_ego=[C.c_uint], ls_step=[C.c_void_p], ls_observe=[C.c_uint], ls_state=[C.c_void_p] * 4, ls_buffer=[C.c_uint, C.c_void_p], ls_info=[C.c_void_p], ls_boxes=[C.c_uint, C.c_void_p], ls_order=[C.c_uint, C.c_uint, C.c_uint, C.c_void_p, C.c_uint], ls_actors=[C.c_uint, C.c_void_p, C.c_uint, C.c_void_p], ls_lanes=[C.c_uint, C.c_double, C.c_void_p, C.c_uint], ls_kinds=[C.c_void_p, C.c_uint], ls_map=[C.c_void_p, C.c_ulonglong]).items(): getattr(l, f).argtypes = [C.c_void_p, *a]
    l.ls_map.restype = C.c_longlong
    return l

def make(rig=None, rig_scale=1., **k):
    """An Env. `rig`: the cameras, LiDARs and radars of a known dataset, one of RIGS, or a rig of a plugin, with pictures `rig_scale` times as wide and high; what else is given comes first. See streetloom.rigs."""
    return Env(**({**_rig(rig, rig_scale), **k} if rig else k))
def _rig(name, scale):
    if name in RIGS: return rigs.rig(name, scale)
    from .plugins import get; r = get("rig", name)
    if scale != 1.: raise ValueError("rig_scale is only for the rigs that come along")
    return dict(r)

from .branching import Branching
class Env(Branching):
    """N independent worlds stepped together. `cameras`: "surround", "front", a list of dicts or None. Dict: x, y, z, yaw, pitch, roll, fov, width, height (those of the environment unless given), and
      lens: one of LENSES, with focal and center in pixels and coefficients k (radial k1 to k3, kannala_brandt k1 to k4, ftheta: angle = k0 + k1 r + k2 r^2 ... with r in pixels); fov then limits what it sees,
      exposure ("auto": from each picture itself), ev (stops), noise (True or shares of white from light and from the sensor), tone (one of TONES), contrast, saturation, vignette, white (gain of red, green, blue),
      event_threshold (change of log brightness, or a pair for up and down), event_spread (how much it varies between pixels), shutter (seconds it is open, for motion blur), flare (of the sun, 1 as in a common lens), drops (of rain on the glass while it rains, 1 for a lens nobody wipes),
      soft (pixels a point spreads over), fringe (pixels red and blue lie apart in the corners), bayer (a sensor with one colour per pixel), sharpen, jpeg (quality 1 to 100, 0: none), glare (halo of lamps at night, 1 as in a common lens), readout (seconds from the first row of the picture to the last: a rolling shutter bends what moves; labels stay those of the middle of that time),
      look (a whole camera by name, one of LOOKS: machine, hdr, ccd, log, phone, action, dashcam, cinema; other settings win over it).
    `look`: the same for all cameras that name none themselves.
    `lidar`: None, True (exact, 64 x 1024), a name from LIDARS, a dict or a list of those for several. Dict: `name` to start from, beams, steps, lower, upper or
      angles (elevation of each beam), fov, start (first column, degrees to the left; half of fov if not given, so the middle column looks ahead and the seam lies behind; a fov below 0 turns to the left instead of to the right), range, x, y, z, yaw, pitch, roll. What makes it realistic, all of it with real=True: noise (metres),
      drop (share lost at random), material (intensity and losses depend on surface and angle; reach: distance at which a surface that reflects 10 % still returns every other pulse),
      air (rain and fog weaken returns and make false ones), sweep (one turn takes the whole step, so what moves is distorted).
    `radar`: None, True, a name from RADARS, a dict (points per step, fov, tall, range, noise, drop, material, reach, x, y, z, yaw, pitch, roll) or a list; cone: [(degrees off the axis, metres), ...] for one that sees less far to the sides. `weather`: a name, a list, or "random" (drawn again at every reset).
    `worn_paint`: how much of the paint on the road is gone, 0 to 1, or a pair of which every start draws a value in between. Labels are the same.
    `voxels`: None, True or a dict: x, y, z (ranges in metres in the car's frame: forward, left, up from the road) and size, the edge of a cube. own_car=True puts the car that is driven into it, which is left out otherwise. True is -40 to 40, -40 to 40, -1 to 5.4 and .4.
      A cube counts as filled when a surface runs through it, so closed things are hollow; the car itself is left out. Needs a GPU with ray tracing.
    `neural`: None, a name ("natural", "cityscapes", "vistas"), a file of weights, a function or a dict (weights, amount, steady, half): also gives the pictures repainted by a neural network, see streetloom.neural.
    `device`: "cuda" gives torch tensors in place on the GPU, "cpu" gives numpy arrays. Where a machine has several cards, "cuda" is the one that torch uses at the moment, "cuda:1" the second; "cpu" draws on the first that CUDA_VISIBLE_DEVICES names. `auto_reset`: finished worlds start over at once and `obs` is already the new start.
    `vram_budget`: limit in MiB for all GPU memory of the simulator; a clear error is raised when it is too small. `full_textures`: load every texture instead of only what the cameras see.
    `map`: a name ("city", "region", "hills"), an OpenDRIVE file (.xodr) or an OpenStreetMap file (.osm, see streetloom.osm, which also has options for it) to drive on instead of the repeating city; `tiles` is then ignored and `map_seed` picks buildings and furniture.
    `tyres`: the ego has an engine with gears, and slides when it asks too much of its tyres, on wet roads sooner; without it the car always follows its wheels.
    `driver_aids`: brakes that do not lock, traction control and stability control of the ego; without them wheels lock and spin. Needs `tyres`.
    `indirect_light`: light thrown back by streets and walls, and sky hidden by buildings; without it shading is faster but flatter.
    `own_car`: cameras see the car that is driven, for views from outside. Without it only its shadow is there; it hardly has an inside, so leave it off for cameras within its body.
    `cyclists`: share of people on bicycles among cars and vans in streets, 0 to 1; there are none on fast roads.
    `motorbikes`: share of motorbikes and scooters in the same way; motorbikes ride on fast roads too.
    `quality`: "light" (fastest), "fast" (rays find corners and soft shadows) or "photo" (light followed over several surfaces, `passes` times for each pixel; seconds for each picture). Labels are the same.
    `scenario`: a name, a function called as scenario(world, rng) whenever a world starts, or a list of which every start draws one, see streetloom.scenario.
    `reward`: a name ("default", "progress", "comfort", "lawful") or a function called as reward(ego, flags) after every step.
    `sensors`: observations of your own: names ("bev", "imu", "inertial", "gnss", "wheels", those of plugins) or a dict {name: function(env, obs)}, see streetloom.plugins.
    `outputs`: which images to make. Leaving some out saves video memory; without "rgb" and "events" it also saves most of the time. Of IMAGES; the first four unless given."""
    def __init__(self, worlds=1, cameras="surround", width=1280, height=720, antialias=True, vehicles=60, pedestrians=60, lidar=None, radar=None, device="cuda", weather="clear", tiles=8, map_seed=1, dt=.05, max_steps=2000, auto_reset=True, shadows=True, shadow_resolution=2048, sun_shadows="auto", ambient_occlusion=True, indirect_light=True, view_distance=480., lod_pixels=.7, pack=None, reward=None, validate=False, vram_budget=None, full_textures=False, outputs=("rgb", "depth", "semantic", "instance"), map=None, tyres=True, scenario=None, max_boxes=64, voxels=None, neural=None, sensors=None, quality="fast", passes=128, look=None, cyclists=.07, motorbikes=.06, own_car=False, worn_paint=0., driver_aids=True):
        from .assets import find_map; map = find_map(map)
        self._made = {k: v for k, v in locals().items() if k not in ("self", "reward", "scenario", "neural", "sensors", "find_map")}
        from . import plugins; self.scenario = plugins._scenario(scenario); self.own_car = bool(own_car); reward = plugins._reward(reward); self._sensors = plugins._sensors(sensors); self._samples = {}; self._tape = None; self._worlds = {}; self._ready = False; self._cars = vehicles; self._people = pedestrians
        self._h = None; self._lib = _library(); cams = {"surround": SURROUND, "front": FRONT, None: []}.get(cameras, cameras) if cameras is None or isinstance(cameras, str) else cameras
        if isinstance(cams, str): raise ValueError(f"unknown camera set {cams!r}")
        device = str(device)
        if not re.fullmatch(r"cpu|cuda(:\d+)?", device): raise ValueError("device must be 'cuda', one of several cards such as 'cuda:1', or 'cpu'")
        outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs); bad = [n for n in outputs if n not in IMAGES]
        if bad or not outputs: raise ValueError(f"outputs must be some of {IMAGES}")
        if neural and not (cams and "rgb" in outputs): raise ValueError("neural needs cameras and the output 'rgb'")
        from .neural import Painter; self._painter = Painter(**(neural if isinstance(neural, dict) else dict(weights=neural))) if neural else None
        if self._painter and self._painter.steady and "flow" not in outputs: raise ValueError("steady needs the output 'flow'")
        self.worlds, self.cameras, self.width, self.height, self.max_steps, self.auto_reset, self.dt = worlds, len(cams), width, height, max_steps, auto_reset, dt; self.max_boxes = max_boxes; self.camera_list = [_cameras.settle(k if look is None or k.get("look") else {"look": look, **k}, width, height) for k in cams]; self.weather, self.worn_paint, self._paint = weather, worn_paint, {}; self._reward = reward; self._weather_ids(weather)
        self.lidars, self.radars = _rangers(lidar, _LIDAR, LIDARS, "lidar"), _rangers(radar, _RADAR, RADARS, "radar"); rays = self.lidars + self.radars; grid = self._grid(voxels); seen = bool(cams or rays or voxels); cuda = device != "cpu" and seen
        if quality not in QUALITIES: raise ValueError(f"quality must be one of {QUALITIES}")
        if not 1 <= int(passes) <= 4096: raise ValueError("passes must be from 1 to 4096")
        if not 0 <= cyclists <= 1: raise ValueError("cyclists must be from 0 to 1")
        if not 0 <= motorbikes <= 1: raise ValueError("motorbikes must be from 0 to 1")
        c = _Config(worlds, len(cams), width, height, 2 if antialias else 1, vehicles, pedestrians, tiles, shadow_resolution, len(rays), (1 if shadows else 0) | (2 if ambient_occlusion else 0) | (0 if indirect_light else 256) | (4 if cuda else 0) | (8 if validate else 0) | (16 if full_textures else 0) | (128 if tyres else 0) | {"auto": 0, "map": 32, "rays": 64}[sun_shadows] | (512 if quality == "light" else 0) | (1024 if own_car else 0) | (0 if driver_aids else 2048) | (int(passes) << 16 if quality == "photo" else 0), int(vram_budget or 0), sum(1 << k for k, n in enumerate(IMAGES) if n not in outputs), map_seed, dt, view_distance, lod_pixels, 1.5, cyclists, motorbikes)
        full = np.array([_cameras.row(k) for k in self.camera_list] or [[0.] * 44], np.float64)
        from .assets import pack as find_pack; pack = pack or find_pack()
        if not pack: self._h = None; raise FileNotFoundError("the city data is not there yet; download it once (1.55 GB) with: streetloom download city")
        table = np.array([["points" in r, *(r[k] for k in ("x", "y", "z", "yaw", "pitch", "roll")), r.get("beams", 2 * len(r.get("cone", []))), r.get("steps", r["rays"]), r.get("start", 0.), r["fov"], r.get("tall", 0.), r["range"], r["noise"], r["drop"], r["reach"], *_rangers_.row(r)] for r in rays] or [[0.]], np.float32); beams = np.array(_rangers_.beams(rays) or [0.], np.float32)
        from .osm import opened
        from ._cuda import card; self._lib.ls_gpu(card(device if cuda else "cpu"))
        with opened(map) as file:
            if file and str(file).lower().endswith(".xodr") and os.path.exists(file): from .standards import provenance; self._source = provenance(file)
            self._h = self._lib.ls_create(C.byref(c), os.fsencode(pack), os.fsencode(file) if file else None, full.ctypes.data, table.ctypes.data, beams.ctypes.data, grid.ctypes.data if grid is not None else None)
        if not self._h: raise RuntimeError(self._lib.ls_error().decode())
        i = _Info(); self._ok(self._lib.ls_info(self._h, C.byref(i))); self.gpu = i.name.decode(); self.instances, self.decals, self.first_actor = i.instances, i.decals, i.first_actor
        self._ego, self._route, self._objects, self._flags = np.zeros((worlds, len(EGO)), np.float32), np.zeros((worlds, 20, 2), np.float32), np.zeros((worlds, 32, 8), np.float32), np.zeros(worlds, np.uint32)
        self._cuda = None; self.device = "cpu"; self._views = {}; self._seen = seen; sizes = [(k["height"], k["width"]) for k in self.camera_list]; mixed = len(set(sizes)) > 1; img = (worlds, sum(h * w for h, w in sizes)) if mixed else (worlds, len(cams), *(sizes or [(0, 0)])[0]); self._boxes = np.zeros((worlds, len(cams), max_boxes, len(BOX)), np.float32) if cams and "boxes" in outputs else None
        if cuda: from ._cuda import Importer; self._cuda = Importer(bytes(i.uuid)); self.device = self._cuda.device
        want = [(0, "rgb", (*img, 3), "|u1"), (1, "depth", img, "<f4"), (2, "semantic", img, "|u1"), (3, "instance", img, "<i4"), (6, "normal", (*img, 3), "|i1"), (7, "flow", (*img, 2), "<f4"), (8, "events", (*img, 4), "|u1")] if cams else []; want = [w for w in want if w[1] in outputs]
        if rays: n = worlds * sum(r["rays"] for r in rays); want += [(4, "_points", (n, 4), "<f4"), (5, "_tags", (n, 2), "<i4")]
        if grid is not None: want.append((9, "_voxels", (worlds * int(np.prod(self.voxels["shape"])) * 5,), "|u1"))
        for k, name, shape, kind in want:
            b = _Buffer(); self._ok(self._lib.ls_buffer(self._h, k, C.byref(b)))
            if cuda: self._views[name] = self._cuda.tensor(b.handle, b.allocation, b.bytes, shape, kind)
            else: self._views[name] = np.frombuffer((C.c_ubyte * b.bytes).from_address(b.host), np.dtype(kind)).reshape(shape); self._views[name].flags.writeable = False
        if grid is not None: v = self._views.pop("_voxels"); n = len(v) // 5; shape = (worlds, *self.voxels["shape"]); self._views["voxel_instance"], self._views["voxel"] = v[:4 * n].view(*((self._cuda.torch.int32,) if cuda else ("<i4",))).reshape(shape), v[4 * n:].reshape(shape)
        if mixed:
            ends = np.cumsum([h * w for h, w in sizes])
            for n in [w[1] for w in want if w[0] not in (4, 5, 9)]: self._views[n] = [self._views[n][:, e - h * w:e].reshape(worlds, h, w, *self._views[n].shape[2:]) for e, (h, w) in zip(ends, sizes)]
        if "events" in self._views: v = self._views["events"]; one = isinstance(v, list); v = v if one else [v]; signed = [e.view(self._cuda.torch.int8) if cuda else e.view(np.int8) for e in v]; a, b = [e[..., 0] for e in signed], [e[..., 1:3] for e in v]; self._views["events"], self._views["event_times"] = (a, b) if one else (a[0], b[0])
        if rays:
            points, tags = self._views.pop("_points"), self._views.pop("_tags"); at = 0
            for name, what, sensors in (("lidar", lidar, self.lidars), ("radar", radar, self.radars)):
                a, b = [], []
                for r in sensors: n = worlds * r["rays"]; a.append(points[at:at + n].reshape(worlds, -1, 4)); b.append(tags[at:at + n].reshape(worlds, -1, 2)); at += n
                if sensors: many = isinstance(what, (list, tuple)); self._views[name], self._views[name + "_tag"] = (a, b) if many else (a[0], b[0])
        self.steps = np.zeros(worlds, np.int64); self.episode = np.zeros(worlds, np.int64); self._seeds = np.zeros(worlds, object); self._scratch = np.zeros(worlds, np.uint32); self._ready = True; self.reset(seed=0)
    def _grid(self, v):
        self.voxels = None
        if not v: return None
        v = {} if v is True else dict(v); d = {**_VOXELS, **v}; bad = [k for k in d if k not in _VOXELS]
        if bad: raise ValueError(f"unknown voxel setting {bad[0]!r}; choose from {tuple(_VOXELS)}")
        n = [round((d[a][1] - d[a][0]) / d["size"]) if d["size"] > 0 else 0 for a in "xyz"]
        if min(n) < 1 or any(abs(k * d["size"] - (d[a][1] - d[a][0])) > 1e-3 for k, a in zip(n, "xyz")): raise ValueError("x, y and z of voxels must be ranges (from, to) of a whole number of voxels")
        self.voxels = {**d, "shape": tuple(n)}; return np.array([d["x"][0], d["y"][0], d["z"][0], d["size"], *n, bool(d["own_car"])], np.float32)
    def _ok(self, code):
        if code: raise RuntimeError(self._lib.ls_error().decode())
    def _weather_ids(self, w):
        if w == "random": return [-1] * self.worlds
        names = [w] * self.worlds if isinstance(w, str) else [w[i % len(w)] for i in range(self.worlds)]; bad = [n for n in names if n not in WEATHER]
        if bad: raise ValueError(f"unknown weather {bad[0]!r}; choose from {WEATHER} or 'random'")
        return [WEATHER.index(n) for n in names]
    def set_weather(self, sky="clear", wet=0., rain=0., fog=0., night=0., world=None):
        """Free mix instead of a preset. `sky`: clear, morning, cloudy, sunset, mist or night; `fog`: density per metre. Lasts until the next reset."""
        v = np.array([("clear", "morning", "cloudy", "sunset", "mist", "night").index(sky), wet, rain, fog, night], np.float32)
        for w in range(self.worlds) if world is None else [world]: self._ok(self._lib.ls_weather(self._h, w, v.ctypes.data)); self._note("W", w, v)
    def worn(self, world=0): """How much of the paint on the road is gone in this world."""; return self._paint.get(world, 0.)
    def _worn(self, seed): lo, hi = self.worn_paint if isinstance(self.worn_paint, (tuple, list)) else (self.worn_paint,) * 2; return float(lo + (hi - lo) * np.random.default_rng([seed, 7]).random())
    def set_paint(self, worn=0., world=None):
        """How much of the paint on the road traffic has worn off: 0 as new, 1 only traces. The labels stay as they are."""
        if not 0 <= worn <= 1: raise ValueError("worn paint goes from 0 to 1")
        for w in range(self.worlds) if world is None else [world]: self._paint[w] = float(worn); self._ok(self._lib.ls_worn(self._h, w, float(worn))); self._note("G", w, float(worn))
    def fly_to(self, place=None, at=None, yaw=0., pitch=0.):
        """Takes the first camera of the first world off the car and puts it at `place` (x, y, z in metres, as in `env.world(0).ego`), looking at the point `at` or in the direction `yaw` and `pitch` (degrees, up is positive).
        It stays there until the next call; without a place it goes back on the car. Lens and size stay as they are. Pictures and their labels are right from anywhere; what is given in the car's frame, such as objects and boxes, still is."""
        if place is None: return self._ok(self._lib.ls_watch(self._h, None))
        p = np.asarray(place, np.float64)
        if p.shape != (3,) or not np.isfinite(p).all(): raise ValueError("place must be x, y and z")
        if not self.camera_list: raise ValueError("there is no camera to move")
        if at is None: turn = np.radians([yaw, pitch])
        else: d = np.asarray(at, np.float64) - p; turn = np.array([np.arctan2(d[1], d[0]), np.arctan2(d[2], np.hypot(d[0], d[1]))])
        self._ok(self._lib.ls_watch(self._h, np.array([*p, *turn], np.float64).ctypes.data))
    def show_own_car(self, on=True):
        """Whether cameras see the car that is driven, from the next picture on. Starts as `own_car` says. Switch it on for views from outside after `fly_to`, and off again for cameras in the car."""
        self._ok(self._lib.ls_show_ego(self._h, int(on)))
    def look(self):
        """Takes the pictures of the present again, without moving time: after `fly_to` or a change of the weather."""
        return self._look()
    def _restart(self, worlds):
        ids = self._weather_ids(self.weather)
        for w in worlds:
            w = int(w); seed = (int(self._seeds[w]) + int(self.episode[w]) * 7_368_787) % 2 ** 63; self._ok(self._lib.ls_reset(self._h, w, seed, ids[w])); self.steps[w] = 0; self.episode[w] += 1; self._note("R", w, seed, ids[w])
            if self.worn_paint != 0.: self.set_paint(self._worn(seed), w)
            if self._painter: self._painter.forget(w)
            if w in self._worlds: self._worlds[w]._begin()
            if self.scenario: self.scenario(self.world(w), np.random.default_rng(seed))
    def _ready_to_change(self):
        if self._cuda: self._cuda.wait()
    def _keep(self, world):
        k = self._lib.ls_keep(self._h, world)
        if k < 0: raise RuntimeError(self._lib.ls_error().decode())
        self._note("K", world, k); self._paint["kept", k] = self.worn(world); return k
    def _put_back(self, number, world):
        self._ok(self._lib.ls_put_back(self._h, number, world)); self._paint[world] = self._paint.get(("kept", number), 0.); self._note("B", number, world)
        if self._painter: self._painter.forget(world)
    def _drop(self, number):
        if self._h: self._lib.ls_forget(self._h, number)
    def _note(self, *event):
        if self._tape: self._tape.note(*event)
    def order(self, world, what, actor=0, *numbers):
        """The lowest level of control, used by streetloom.scenario. `what`: see src/sim/orders.rs. Returns the actor's number."""
        k = self._query(world, what, actor, *numbers); self._note("O", world, what, actor, np.array([np.nan if n is None else n for n in numbers], np.float64)); return k
    def _query(self, world, what, actor=0, *numbers):
        v = np.array([np.nan if n is None else n for n in numbers], np.float64); k = self._lib.ls_order(self._h, world, what, actor, v.ctypes.data, len(v))
        if k < 0: raise ValueError(self._lib.ls_error().decode())
        return k
    def _actors(self, world, rows, about): self._ok(self._lib.ls_actors(self._h, world, rows.ctypes.data, len(rows), about.ctypes.data))
    def world(self, i=0):
        """World `i` for scenarios: its cars, people and triggers."""
        from .scenario import World
        if not 0 <= i < self.worlds: raise IndexError(f"there are {self.worlds} worlds")
        return self._worlds.get(i) or self._worlds.setdefault(i, World(self, i))
    def record(self, path, poses=False):
        """Writes everything needed to drive all this again to `path`: about 1 MB per hour and world. `poses`: also where everybody was, which later
        versions of the simulator can still play back. All worlds start again. Ends with `stop_recording()` or `close()`."""
        from .replay import Tape
        self.stop_recording(); self._tape = Tape(self, path, poses); return self.reset(seed=0) if not self._ready else self.reset(worlds=None)
    def stop_recording(self):
        if self._tape: self._tape.close(); self._tape = None
    def _look(self, images=True):
        self._ok(self._lib.ls_state(self._h, self._ego.ctypes.data, self._route.ctypes.data, self._objects.ctypes.data, self._scratch.ctypes.data)); out = {}
        if self._seen and images: self._ok(self._lib.ls_observe(self._h, 0 if self._cuda else 1)); out.update(self._views)
        if self._painter and "rgb" in out: v = out["rgb"]; out["neural"] = [self._painter(p, f, i) for i, (p, f) in enumerate(zip(v, out.get("flow") or [None] * len(v)))] if isinstance(v, list) else self._painter(v, out.get("flow"))
        more = (("boxes", self._boxes),) if self._boxes is not None and images else ()
        if more: self._ok(self._lib.ls_boxes(self._h, self.max_boxes, self._boxes.ctypes.data))
        for n, a in (("ego", self._ego), ("route", self._route), ("objects", self._objects), *more): out[n] = self._cuda.torch.from_numpy(a).to(self.device) if self._cuda else a.copy()
        for n, f in self._sensors.items(): out[n] = f(self, out)
        self._samples = {n: out[n] for n in (*(("neural",) if "neural" in out else ()), *self._sensors)}; return out
    def reset(self, seed=None, worlds=None):
        """Starts all worlds (or those listed) again. The same seed gives the same episode. `seed`: a number, or one for each world that starts."""
        worlds = np.arange(self.worlds) if worlds is None else np.atleast_1d(np.asarray(worlds, np.int64))
        if seed is not None:
            seeds = [int(seed) * 1_000_003 + int(w) for w in worlds] if np.ndim(seed) == 0 else [int(s) * 1_000_003 for s in seed]
            if len(seeds) != len(worlds): raise ValueError(f"{len(worlds)} worlds start but {len(seeds)} seeds were given")
            for w, s in zip(worlds, seeds): self._seeds[w] = s; self.episode[w] = 0
        if self._cuda: self._cuda.wait()
        self._restart(worlds); return self._look()
    def _advance(self, actions):
        """Moves all worlds one step and judges them. Nothing starts again and nothing is drawn."""
        if self._cuda: self._cuda.wait()  # nobody may still read the images that are about to be overwritten
        if actions is not None:
            actions = actions.detach().cpu().numpy() if hasattr(actions, "detach") else np.asarray(actions)
            if actions.shape not in ((2,), (1, 2), (self.worlds, 2)): raise ValueError(f"actions are [acceleration, steering], from -1 to 1, for each world: the shape is ({self.worlds}, 2), or (2,) for the same in all of them, and not {actions.shape}")
            actions = np.ascontiguousarray(np.broadcast_to(actions, (self.worlds, 2)), np.float32)
            bad = ~np.isfinite(actions).all(1) & ~np.isnan(actions).all(1)      # a whole row of nan hands the world to the built-in driver
            if bad.any(): raise ValueError(f"the actions of the worlds {np.flatnonzero(bad).tolist()[:8]} are not numbers (nan or infinite). Only a row that is nan as a whole has a meaning: the built-in driver drives")
        for w in self._worlds.values(): w._tick()
        self._ok(self._lib.ls_step(self._h, None if actions is None else actions.ctypes.data)); self._note("S", actions); self._ok(self._lib.ls_state(self._h, self._ego.ctypes.data, self._route.ctypes.data, self._objects.ctypes.data, self._flags.ctypes.data)); self.steps += 1
        f = self._flags.copy(); ego = self._ego.copy(); crash = (f & (HIT_VEHICLE | HIT_PERSON | HIT_STATIC | OFF_ROAD | OFF_ROUTE)) != 0; truncated = ((self.steps >= self.max_steps) | (f & TRIP_END != 0)) & ~crash
        reward = np.asarray(self._reward(ego, f), np.float32) if self._reward else (ego[:, 11] - .05 * np.abs(ego[:, 6]) - 20. * crash - 5. * ((f & RED_LIGHT) != 0)).astype(np.float32); return f, ego, reward, crash, truncated
    def step(self, actions=None, images=True):
        """`actions`: throttle and steering in [-1, 1] for each world, or None for the built-in driver; it also drives the worlds whose row is nan. Returns obs, reward, terminated, truncated, info. `images=False` skips rendering for this step."""
        f, ego, reward, crash, truncated = self._advance(actions); done = crash | truncated
        if self.auto_reset and done.any(): self._restart(np.flatnonzero(done))
        obs = self._look(images); info = {"flags": f, "ego_before_reset": ego, "steps": self.steps.copy()}
        if self._cuda: t = self._cuda.torch; reward, crash, truncated = (t.from_numpy(np.asarray(a)).to(self.device) for a in (reward, crash, truncated))
        return obs, reward, crash, truncated, info
    def stats(self):
        """GPU milliseconds of the last render, by pass, and the video memory this process uses."""
        i = _Info(); self._ok(self._lib.ls_info(self._h, C.byref(i))); return {"gpu_ms": i.gpu_ms, **dict(zip(PASSES, i.passes)), "vram_mib": i.vram / 2 ** 20}
    def lanes(self, world=0, radius=80.):
        """The lane map around the own car, for a world: a list of lines, each `kind` (one of `streetloom.control.KINDS`: the centre of a lane, a divider between lanes of one direction, the middle between two directions,
        the edge of the road, a way through a junction, a crossing, a stop line), `lane` (its number, or that of the crossing) and `points` (n, 3), forward, left and up from the car."""
        from .control import KINDS; rows = 4096
        while True:
            v = np.zeros((rows, 6)); n = self._lib.ls_lanes(self._h, world, radius, v.ctypes.data, rows)
            if n < 0: raise RuntimeError(self._lib.ls_error().decode())
            if n <= rows: break
            rows = n
        v = v[:n]; cuts = np.flatnonzero(np.diff(v[:, 0])) + 1; return [dict(kind=KINDS[int(p[0, 1])], lane=int(p[0, 2]), points=p[:, 3:].astype(np.float32)) for p in np.split(v, cuts) if len(p)]
    def _mirrors(self, size):
        """What the mirrors add to the width of a box of `boxes`, in metres: 0 for what has none. Datasets differ in whether they count them."""
        if getattr(self, "_kinds", None) is None: n = self._lib.ls_kinds(self._h, None, 0); self._kinds = np.zeros((max(n, 0), 4)); self._lib.ls_kinds(self._h, self._kinds.ctypes.data, n)
        k = self._kinds; off = np.abs(np.stack([k[:, 0], k[:, 1] + k[:, 3], k[:, 2]], 1) - np.asarray(size, float)).max(1); i = int(off.argmin()); return float(k[i, 3]) if off[i] < .05 else 0.
    @property
    def map(self):
        """The whole map as data: lanes and how they connect, markings, crossings, lights and signs. See `streetloom.hdmap.Map`."""
        if getattr(self, "_map", None) is None:
            from .hdmap import Map; n = self._lib.ls_map(self._h, None, 0); b = C.create_string_buffer(max(n, 1))
            if n < 0 or self._lib.ls_map(self._h, b, n) != n: raise RuntimeError(self._lib.ls_error().decode())
            import json; self._map = Map({**json.loads(b.raw[:n]), **getattr(self, "_source", {})})
        return self._map
    def close(self):
        if getattr(self, "_h", None):
            self.stop_recording()
            self._views = {}
            if self._cuda: self._cuda.close()
            self._lib.ls_destroy(self._h); self._h = None
    __del__ = close
    def __enter__(self): return self
    def __exit__(self, *a): self.close()

def __getattr__(name):
    if name in ("Dataset", "dataset"): import importlib; m = importlib.import_module(".dataset", __name__); return m if name == "dataset" else m.Dataset
    if name in ("plugins", "assets", "config", "neural", "scenario", "osm", "hdmap", "roads", "labels", "standards", "motion", "openlabel", "openscenario", "quality", "hard", "pointmap", "replay", "remote", "cli", "branching", "search", "models", "sensors", "torch_data", "tools", "tasks", "pilot", "http_api", "mcp_server", "skills"): import importlib; return importlib.import_module("." + name, __name__)
    if name == "connect": from .remote import connect; return connect
    if name == "Replay": from .replay import Replay; return Replay
    raise AttributeError(f"module 'streetloom' has no attribute {name!r}")

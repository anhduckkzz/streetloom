"""Datasets for training: pictures and labels in the formats that others read, and a list of frames to search in.

    env = streetloom.make(cameras="front", outputs=streetloom.dataset.OUTPUTS, weather="random", device="cpu")
    with streetloom.Dataset("out", env, formats=("coco", "yolo", "kitti", "nuscenes", "video", "vqa")) as d:
        env.reset(seed=1)
        for _ in range(2000): d.step()                                      # as env.step, and every tenth step is written (every=10)
    rows = streetloom.dataset.Frames("out").find(classes="person", nearer=15, weather="rain")

or in one go: python -m streetloom.dataset make out --frames 500 --formats coco,yolo,vqa        python -m streetloom.dataset find out --class person --nearer 15

A scene is what one world does from one start to the next. Whole scenes go to `val` or `train`, so that no scene is in both. Formats:
  coco      annotations/instances_<split>.json: boxes, masks (RLE), and more for each object: track_id, distance, speed, visibility, box3d
  yolo      labels/<split>/*.txt and data.yaml: boxes for Ultralytics    yolo_seg    outlines instead of boxes (needs OpenCV)
  kitti     kitti/training: image_2, label_2, calib, velodyne, and split lists. Only cameras without distortion
  nuscenes  nuscenes: the tables of nuScenes (v1.0-<split>) with pictures and LiDAR, for tools that read 3D boxes from several cameras
  mmdet3d   the same, and nuscenes/nuscenes_infos_<split>.pkl, which MMDetection3D reads directly (info_version 1.1)
  video     videos/*.mp4, one for each scene and camera (needs PyAV or OpenCV)
  vqa       vqa/<split>.jsonl: questions and answers about each front picture, in the layout of LLaVA, and with "video" what happens in each scene
  voc  cityscapes  coco_panoptic  bdd100k  mapillary                       objects and areas in pictures
  mot  kitti_tracking                                                      objects that keep their number (bdd100k does as well)
  kitti_road  tusimple  culane  llamas                                     roads and lanes (bdd100k: lane marks and drivable area)
  gtsdb  gtsrb  tt100k  mtsd  bosch_lights  lisa_lights                    signs and lights
  openlane  scene_flow  kitti_flow  openlabel                              lane topology (OpenLane-V2), motion of points and pixels, ASAM OpenLABEL
  maps      depth (16 bit PNG, 1/256 m as in KITTI, 0 = nothing or beyond 255 m), semantic (class numbers), instance (R + 256 G + 65536 B)
Each of these lies in a folder of its name, arranged and numbered as the original; more about them in streetloom.labels. Drives without pictures for motion forecasting: streetloom.motion. Only hard cases: streetloom.hard. Checking labels: streetloom.quality.
frames.jsonl and scenes.jsonl are always written: everything known about each frame, with cameras, places of the car, objects and events.

How much of an object can be seen (`visibility`) is an estimate: its visible pixels, against what such an object usually fills of its outer rectangle.
"""
import argparse, hashlib, json, math, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import WEATHER, cameras as _cam, hard, labels as _labels
from ._rangers import axes as _axes, layout as _layout
from .scenario import ADULTS, FALLEN, KINDS as _CARS, WRECK

FORMATS = ("coco", "yolo", "yolo_seg", "kitti", "nuscenes", "mmdet3d", "video", "vqa", "maps", *_labels.WRITERS); OUTPUTS = ("rgb", "depth", "semantic", "instance", "boxes")
CLASSES = {7: "traffic light", 8: "traffic sign", 12: "person", 13: "rider", 14: "car", 15: "truck", 16: "bus", 19: "bicycle", 18: "motorcycle"}  # numbers of `semantic` that get boxes; new ones at the end, so that the numbers in COCO and YOLO files stay
EVENTS = ("hit_vehicle", "hit_person", "hit_static", "off_road", "red_light", "off_route", "trip_end"); LIGHTS = ("none", "green", "yellow", "red")
_FILL = {7: .85, 8: .8, 12: .5, 13: .5, 14: .72, 15: .8, 16: .85, 18: .5, 19: .45}
_KITTI = {12: "Pedestrian", 14: "Car", 15: "Truck", 16: "Misc", 18: "Misc", 19: "Cyclist"}
_NUSC = {8: None, 7: None, 13: None, 12: "human.pedestrian.adult", 14: "vehicle.car", 15: "vehicle.truck", 16: "vehicle.bus.rigid", 18: "vehicle.motorcycle", 19: "vehicle.bicycle"}
_DET3D = ("car", "truck", "trailer", "bus", "construction_vehicle", "bicycle", "motorcycle", "pedestrian", "traffic_cone", "barrier"); _DET3D_ATTR = ("cycle.with_rider", "cycle.without_rider", "pedestrian.moving", "pedestrian.standing", "pedestrian.sitting_lying_down", "vehicle.moving", "vehicle.parked", "vehicle.stopped")      # classes and attributes of MMDetection3D
_NUSC_NAMES = ("human.pedestrian.adult", "human.pedestrian.child", "human.pedestrian.wheelchair", "human.pedestrian.stroller", "human.pedestrian.personal_mobility", "human.pedestrian.police_officer", "human.pedestrian.construction_worker", "animal", "vehicle.car", "vehicle.motorcycle", "vehicle.bicycle", "vehicle.bus.bendy", "vehicle.bus.rigid", "vehicle.truck", "vehicle.construction", "vehicle.emergency.ambulance", "vehicle.emergency.police", "vehicle.trailer", "movable_object.barrier", "movable_object.trafficcone", "movable_object.pushable_pullable", "movable_object.debris", "static_object.bicycle_rack")

def _doing(t):
    """What an object does, in the words of nuScenes."""
    moving = t["speed"] > .3
    if t["cls"] == "person": return "pedestrian.sitting_lying_down" if t.get("lying") else "pedestrian.moving" if moving else "pedestrian.standing"
    return ("cycle.with_rider" if t.get("ridden") else "cycle.without_rider") if t["cls"] in ("bicycle", "motorcycle") else "vehicle.moving" if moving else "vehicle.stopped"
def _host(a): return a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)
def _r(v, n=3): return [round(float(x), n) for x in v]
def _token(*a): return hashlib.md5("/".join(map(str, a)).encode()).hexdigest()
def quaternion(R):
    """(w, x, y, z) of a rotation matrix."""
    R = np.asarray(R, float); K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0], [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0], [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    x, y, z, w = np.linalg.eigh(K)[1][:, 3]; s = -1. if w < 0 else 1.; return [float(s * v) for v in (w, x, y, z)]
def turned(yaw, slope=0., bank=0.):
    """Columns: forward, left and up of something that stands like this."""
    s, c = math.sin(yaw), math.cos(yaw); f = np.array([c, s, slope]) / math.sqrt(1 + slope * slope)   # metres of rise per metre; a bank above 1 is that of a car that has rolled over: 45 degrees and what is more in radians
    if abs(bank) <= 1: l = np.array([-s, c, bank])
    else: a = math.copysign(abs(bank) - 1 + math.pi / 4, bank); up, on = math.sin(a), math.cos(a); l = np.array([-s * on - f[2] * c * up, c * on - f[2] * s * up, up])
    l = l - (l @ f) * f; l = l / math.sqrt(l @ l); return np.stack([f, l, np.cross(f, l)], 1)

def rle(mask, x0=0, width=None):
    """The mask of an object as COCO stores it, compressed. `mask` may be only the columns from `x0` on of a picture `width` wide."""
    h, w = mask.shape; width = width or w; v = np.concatenate([[False], mask.T.reshape(-1).astype(bool), [False]]); at = np.flatnonzero(v[1:] != v[:-1]) + x0 * h; total = h * width
    n = np.diff(np.concatenate([[0], at, [total]])); n = n[:-1] if len(n) > 1 and n[-1] == 0 else n; out = []
    for i, x in enumerate(n.tolist()):
        if i > 2: x -= int(n[i - 2])
        while True:
            c = x & 31; x >>= 5; more = x != -1 if c & 16 else x != 0; out.append(chr((c | 32 if more else c) + 48))
            if not more: break
    return dict(size=[h, width], counts="".join(out))

def _outlines(mask, x0, y0, w, h):
    """The outlines of a mask, joined to one by thin bridges as Ultralytics does, as shares of the picture."""
    import cv2
    parts = [c[:, 0] for c in cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
    if not parts: return None
    parts.sort(key=lambda c: -abs(cv2.contourArea(c))); p = parts[0].astype(float)
    if len(p) < 3: return None
    for q in parts[1:]:
        d = ((p[:, None] - q[None]) ** 2).sum(-1); i, j = np.unravel_index(d.argmin(), d.shape); p = np.concatenate([p[:i + 1], q[j:], q[:j + 1], p[i:]])
    return ((p + [x0 + .5, y0 + .5]) / [w, h]).clip(0, 1)

def _save(path, a, quality):
    try: import cv2
    except ImportError:
        from PIL import Image; Image.fromarray(a).save(path, **(dict(quality=quality) if path.endswith("jpg") else {})); return
    if a.ndim == 3: a = a[..., ::-1]
    ok, b = cv2.imencode(os.path.splitext(path)[1], a, [cv2.IMWRITE_JPEG_QUALITY, quality] if path.endswith("jpg") else [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok: raise OSError(f"could not write {path}")
    with open(path, "wb") as f: f.write(b.tobytes())

class _Video:
    def __init__(self, path, w, h, rate):
        self.w, self.h = w & ~1, h & ~1
        try:
            import av; from fractions import Fraction; self.f = av.open(path, "w"); self.s = self.f.add_stream("libx264", rate=Fraction(rate).limit_denominator(1000)); self.s.width, self.s.height, self.s.pix_fmt, self.s.options = self.w, self.h, "yuv420p", {"crf": "18"}; self.av = av
        except ImportError:
            try: import cv2
            except ImportError: raise ImportError("videos need PyAV (pip install av) or OpenCV (pip install opencv-python)") from None
            self.av = None; self.f = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), rate, (self.w, self.h))
    def add(self, a):
        a = np.ascontiguousarray(a[:self.h, :self.w])
        if self.av: self.f.mux(self.s.encode(self.av.VideoFrame.from_ndarray(a, format="rgb24")))
        else: self.f.write(a[..., ::-1])
    def close(self):
        if self.av: self.f.mux(self.s.encode()); self.f.close()
        else: self.f.release()

class Dataset:
    """Writes what `env` sees into `folder`. `every`: only each so-many-th step. `val`: share of the scenes kept for validation. `min_pixels`: objects of which less can be seen get no label, nor do those
    farther than `max_distance`. `keep`: a function of the row that goes into frames.jsonl; frames for which it says no are not written (see streetloom.hard). `image`: "jpg" or "png". `classes`: numbers of `semantic` to label, all of CLASSES unless given. `lanes`: metres round the car within which the lane map goes into frames.jsonl.
    `name` goes in front of all file names. A folder that already holds a dataset is refused."""
    def __init__(self, folder, env, formats=("coco",), every=10, val=.2, min_pixels=30, max_distance=150., image="jpg", quality=95, classes=None, lanes=None, name="", questions=6, convention=None, map_radius=90., keep=None):
        formats = (formats,) if isinstance(formats, str) else tuple(formats); known = tuple(dict.fromkeys((*FORMATS, *_labels.WRITERS))); bad = [f for f in formats if f not in known]
        if bad: raise ValueError(f"unknown format {bad[0]!r}; choose from {known}")
        if "mmdet3d" in formats and "nuscenes" not in formats: formats += ("nuscenes",)
        if "yolo" in formats and "yolo_seg" in formats: raise ValueError("yolo and yolo_seg use the same files: choose one")
        if image not in ("jpg", "png"): raise ValueError("image is 'jpg' or 'png'")
        need = {"rgb", "boxes"} | ({"depth", "semantic", "instance"} if "maps" in formats else set()) | ({"instance", "semantic"} if {"coco", "yolo_seg"} & set(formats) else set()) | {o for f in formats if f in _labels.WRITERS for o in _labels.WRITERS[f].needs}; lack = sorted(need - set(env._made["outputs"] if not isinstance(env._made["outputs"], str) else [env._made["outputs"]]))
        if lack or not env.camera_list: raise ValueError(f"these formats need cameras and outputs={tuple(sorted(need))}; missing: {', '.join(lack) or 'cameras'}")
        flat = [f for f in formats if f == "kitti" or getattr(_labels.WRITERS.get(f), "pinhole", False)]
        if flat and any(c["kind"] not in (0, 4) or any(c["k"]) for c in env.camera_list): raise ValueError(f"the format of {flat[0]} has no place for lens distortion: use pinhole cameras")
        if "yolo_seg" in formats:
            try: import cv2  # noqa: F401
            except ImportError: raise ImportError("yolo_seg needs OpenCV (pip install opencv-python)") from None
        if os.path.exists(os.path.join(folder, "frames.jsonl")): raise FileExistsError(f"{folder} already holds a dataset")
        self.folder, self.env, self.formats, self.every, self.val, self.min_pixels, self.far, self.image, self.quality, self.name, self.questions, self.reach = folder, env, formats, int(every), float(val), min_pixels, max_distance, image, quality, name, questions, lanes; self.keep, self.written = keep, 0; self.convention, self.map_radius, self._links = dict(convention or {}), float(map_radius), []; odd = set(self.convention) - {"line", "hidden"}
        if odd or self.convention.get("line", "middle") not in ("middle", "inner", "outer"): raise ValueError("convention is a dict with line='middle', 'inner' or 'outer' and hidden=True or False")
        self.classes = {**{k: v for k, v in CLASSES.items() if k in (classes or CLASSES)}, **{k: CLASSES[k] for k in classes or () if k not in CLASSES}}; self.number = {k: i for i, k in enumerate(self.classes)}; self.frames = 0; self._n = 0; self._scene = [None] * env.worlds; self._count = 0; self._coco = {}; self._nusc = {}; self._infos = {}; self._kitti = {"train": [], "val": []}; self._files = {}
        labels = [c["label"] or f"cam{i}" for i, c in enumerate(env.camera_list)]; self.labels = [f"{l}_{i}" if labels.count(l) > 1 else l for i, l in enumerate(labels)]; self._pool = ThreadPoolExecutor(4); self._jobs = []; self._sets = {s: 0 for s in ("train", "val")}
        self._R = [_cam.axes(c).T for c in env.camera_list]; self._K = [[[c["focal"][0], 0, c["center"][0]], [0, c["focal"][1], c["center"][1]], [0, 0, 1]] for c in env.camera_list]; os.makedirs(folder, exist_ok=True); self._out("frames.jsonl", ""); self._out("scenes.jsonl", ""); self._writers = [_labels.WRITERS[f](self) for f in formats if f in _labels.WRITERS]
    # ---- files
    def _path(self, *p): f = os.path.join(self.folder, *p); os.makedirs(os.path.dirname(f), exist_ok=True); return f
    def _out(self, name, text):
        if name not in self._files: self._files[name] = open(self._path(*name.split("/")), "w", encoding="utf8", newline="\n")
        self._files[name].write(text)
    def _picture(self, path, a):
        self._jobs.append(self._pool.submit(_save, self._path(*path.split("/")), a, self.quality))
        while len(self._jobs) > 64: self._jobs.pop(0).result()
    # ---- driving
    def step(self, actions=None, images=False):
        """As `env.step`, but pictures are only drawn for the steps that are written, unless `images`."""
        due = (self._n + 1) % self.every == 0; out = self.env.step(actions, images=due or images); self._n += 1; self._note(_host(out[4]["flags"]))
        for w in range(self.env.worlds): self._begin(w)
        if due: self.save(out[0])
        return out
    def _note(self, flags):
        """What happened in this step belongs to the scene that was running."""
        for w, s in enumerate(self._scene):
            if s is None: continue
            now = {e for i, e in enumerate(EVENTS) if int(flags[w]) >> i & 1}; s["last"] += self.env.dt
            for e in sorted(now - s["now"]): s["events"].append(dict(time=round(s["last"], 3), event=e)); s["new"].append(e)
            s["now"] = now
    def _begin(self, w):
        e = self.env; key = (e._seeds[w], int(e.episode[w])); s = self._scene[w]
        if s and s["key"] == key: return s
        if s: self._end(s)
        k = self._count; self._count += 1; split = "val" if self.val > 0 and math.floor((k + 1) * self.val + 1e-9) > math.floor(k * self.val + 1e-9) else "train"; self._sets[split] += 1; sky = int(e.world(w)._read_about()[6]); u = getattr(e.scenario, "name", None) or getattr(e.scenario, "__name__", None) if e.scenario else None
        s = self._scene[w] = dict(name=f"{self.name}s{k:05d}", index=k, key=key, world=w, split=split, seed=(int(key[0]) + (key[1] - 1) * 7_368_787) % 2 ** 63, weather=WEATHER[sky] if sky >= 0 else "own", scenario=getattr(e.world(w), "story", None) or u, events=[], now=set(), new=[], frames=0, last=float(e.steps[w] * e.dt), videos={}, at=None, tracks={}, samples=[]); return s
    def _end(self, s):
        for v in s["videos"].values(): v.close()
        if not s["frames"] and not s["events"]: return
        row = {k: s[k] for k in ("name", "split", "weather", "scenario", "seed", "world", "events", "frames")}; row["seconds"] = round(s["last"], 3); self._out("scenes.jsonl", json.dumps(row) + "\n")
        if "nuscenes" in self.formats and s["samples"]: self._nusc_scene(s)
        for x in self._writers: x.scene(s)
        if {"vqa", "video"} <= set(self.formats) and s["videos"]:
            self._out(f"vqa/{s['split']}_video.jsonl", json.dumps(dict(id=s["name"], video=f"videos/{s['name']}_{self.labels[0]}.mp4", category="events", conversations=[{"from": "human", "value": "<video>\nWhat happens to the car that carries the camera, and when?"}, {"from": "gpt", "value": _story(s["events"])}])) + "\n")
    def save(self, obs):
        """Writes one frame of every world. Only needed when you call `env.step` yourself."""
        for w in range(self.env.worlds): self._frame(w, obs, self._begin(w))
        self.frames += 1
    def _frame(self, w, obs, s):
        e = self.env; world = e.world(w); world._stale = True; g = world.ego; size = world.size; at = np.array([g.x, g.y, g.z])
        if s["at"] is not None: at[:2] = s["at"][:2] + (at[:2] - s["at"][:2] + size / 2) % size - size / 2   # the city repeats, a scene does not jump
        s["at"] = at; R = turned(g.yaw, g.slope, g.bank); ego = _host(obs["ego"][w]); name = f"{s['name']}_f{s['frames']:05d}"; time = round(float(e.steps[w] * e.dt), 3); origin = np.array([*world.origin, 0.]); cams = []; pictures = []; seen = []; shot = _labels.Frame(self, world, s, at - origin, R, time); shot.obs = obs; shot.row_ego = dict(speed=round(g.speed, 3), yaw=round(g.yaw, 5), yaw_rate=round(float(ego[12]), 4)); clock = world.time
        for c, k in enumerate(e.camera_list):
            pic = lambda n: _host(obs[n][c][w] if isinstance(obs[n], list) else obs[n][w, c])
            rgb = np.array(pic("rgb")); W, H = k["width"], k["height"]; file = f"images/{s['split']}/{name}_{self.labels[c]}.{self.image}"; things = []; who = world.actors; first = e.first_actor
            ids, sem = (np.array(pic(n)) if n in obs else None for n in ("instance", "semantic"))
            for b in _host(obs["boxes"][w, c]).astype(float):
                kind = int(b[1])
                if kind not in self.classes or b[6] < self.min_pixels or b[19] > self.far: continue
                full = [max(b[7], 0.), max(b[8], 0.), min(b[9], W), min(b[10], H)]; space = max((full[2] - full[0]) * (full[3] - full[1]), 1.)
                things.append(dict(id=int(b[0]), cls=self.classes[kind], box=_r(b[2:6], 1), full=_r(full, 1), pixels=int(b[6]), visibility=round(min(1., b[6] / (_FILL[kind] * space)), 2), center=_r(b[11:14]), size=_r(b[14:17]), yaw=round(b[17], 4), speed=round(b[18], 2), distance=round(b[19], 2)))
                if kind in (7, 8):
                    t = things[-1]; what = e.map.shows(t["id"], g.yaw + math.atan2(t["center"][1] - k["y"], t["center"][0] - k["x"]), clock)
                    if what and kind == 7 and world.lights_set: what = world.light(t["id"])
                    if what: t["color" if kind == 7 else "type"] = what
                if kind in (12, 18, 19): self._more(things, who, int(b[0]) - first, kind, ids, sem)
            cams.append(dict(label=self.labels[c], file=file, width=W, height=H, lens=k["lens"], K=self._K[c], distortion=k["k"], place=[k["x"], k["y"], k["z"]], rotation=np.round(self._R[c], 7).tolist(), objects=things)); pictures.append(rgb); seen.append((file, rgb, W, H, things, ids, sem))
        row = dict(frame=name, scene=s["name"], split=s["split"], time=time, world=w, weather=s["weather"], scenario=s["scenario"], ego=dict(place=_r(at - origin), yaw=round(g.yaw, 5), slope=round(g.slope, 5), bank=round(g.bank, 5), speed=round(g.speed, 3), acceleration=round(g.acceleration, 3), steer=round(float(ego[5]), 4), speed_limit=round(float(ego[8]), 2), light=LIGHTS[int(ego[9])] if 0 <= ego[9] < 4 else "none", stop_distance=round(float(ego[10]), 2)), events=s["new"], worn_paint=round(e.worn(w), 3), cameras=cams); row["cases"] = hard.cases(row)
        if self.keep and not self.keep(row): return
        self.written += 1
        for c, (file, rgb, W, H, things, ids, sem) in enumerate(seen):
            pic = lambda n: _host(obs[n][c][w] if isinstance(obs[n], list) else obs[n][w, c]); self._picture(file, rgb)
            if "video" in self.formats:
                if c not in s["videos"]: s["videos"][c] = _Video(self._path("videos", f"{s['name']}_{self.labels[c]}.mp4"), W, H, 1 / (e.dt * self.every))
                s["videos"][c].add(rgb)
            masks = [self._mask(ids, sem, t) for t in things] if {"coco", "yolo_seg"} & set(self.formats) else None
            if "coco" in self.formats: self._to_coco(s, file, W, H, things, masks, c, name)
            if "yolo" in self.formats or "yolo_seg" in self.formats: self._to_yolo(s, file, W, H, things, masks)
            if "kitti" in self.formats: self._to_kitti(s, rgb, W, H, things, c, obs, w)
            if "maps" in self.formats:
                d = pic("depth"); self._picture(f"depth/{s['split']}/{name}_{self.labels[c]}.png", np.where(d < 65535 / 256, np.nan_to_num(d) * 256, 0).round().astype(np.uint16)); self._picture(f"semantic/{s['split']}/{name}_{self.labels[c]}.png", sem)
                self._picture(f"instance/{s['split']}/{name}_{self.labels[c]}.png", np.stack([ids >> 8 * q & 255 for q in range(3)], -1).astype(np.uint8))
            if self._writers:
                p = _labels.Pic(self, shot, c, obs, rgb, things, ids, sem, f"{name}_{self.labels[c]}", file); shot.pictures.append(p)
                for x in self._writers: x.picture(p)
        if self.reach: row["lanes"] = [dict(kind=l["kind"], lane=l["lane"], points=np.round(l["points"], 2).tolist()) for l in e.lanes(w, self.reach)]
        if e.lidars:
            points, tags = obs["lidar"], obs["lidar_tag"]; many = isinstance(points, list); row["lidar"] = []
            for i, l in enumerate(e.lidars):
                p, t = (_host((a[i] if many else a)[w]) for a in (points, tags)); hit = p[:, :3].any(1); file = f"lidar/{name}_{l.get('label') or i}.bin"; self._path(*file.split("/")); np.concatenate([p[hit], t[hit, :1].astype(np.float32)], 1).astype(np.float32).tofile(os.path.join(self.folder, file)); row["lidar"].append(dict(file=file, columns=["x", "y", "z", "intensity", "class"], place=[l["x"], l["y"], l["z"]], rotation=_axes(l).tolist()))
        self._out("frames.jsonl", json.dumps(row) + "\n"); shot.row = row
        for x in self._writers: x.frame(shot)
        if "nuscenes" in self.formats: s["samples"].append(self._nusc_sample(row, R, at - origin, pictures, obs, w))
        if "vqa" in self.formats:
            seed = np.random.default_rng([s["seed"] % 2 ** 32, s["frames"]]); front = min(range(len(cams)), key=lambda i: abs(math.remainder(e.camera_list[i]["yaw"], 360)))
            for i, (what, q, a) in enumerate(ask(row, front, seed, self.questions, float(e.camera_list[front]["yaw"]))): self._out(f"vqa/{s['split']}.jsonl", json.dumps(dict(id=f"{name}_{i}", image=cams[front]["file"], category=what, conversations=[{"from": "human", "value": "<image>\n" + q}, {"from": "gpt", "value": a}])) + "\n")
        s["new"] = []; s["frames"] += 1
    def _more(self, things, actors, k, kind, ids, sem):
        """What only people, bicycles and motorcycles have: `age`, `lying`, `ridden`. The rider becomes an object of its own, with the same number."""
        t = things[-1]; a = actors[k] if 0 <= k < len(actors) else None
        if a is None: return
        flat = t["size"][2] < min(1.1, .8 * max(t["size"][:2]))          # a fall takes a moment: who still stands does not lie
        if kind == 12: t["age"] = "child" if a[13] >= ADULTS else "adult"; t["lying"] = bool(int(a[15]) & FALLEN) and flat; return
        t["ridden"] = not int(a[15]) & WRECK; t["lying"] = not t["ridden"] and flat
        if sem is None or 13 not in self.classes: return
        x0, y0, x1, y1 = (int(v) for v in (math.floor(t["box"][0]), math.floor(t["box"][1]), math.ceil(t["box"][2]), math.ceil(t["box"][3]))); mine = ids[y0:y1, x0:x1] == t["id"]; part = sem[y0:y1, x0:x1]
        def tight(c):
            y, x = np.nonzero(mine & (part == c)); return (None, 0) if len(x) < self.min_pixels else ([float(x0 + x.min()), float(y0 + y.min()), float(x0 + x.max() + 1), float(y0 + y.max() + 1)], len(x))
        (bike, n), (man, m) = tight(kind), tight(13); t = things.pop()
        if bike: things.append({**t, "box": bike, "pixels": n})
        if man: things.append({**t, "cls": self.classes[13], "box": man, "pixels": m, "age": "child" if int(a[13]) == _CARS.index("cyclist_child") else "adult"})
    def _mask(self, ids, sem, t):
        """Pixels of an object, in the columns of its box. A sign and its post share a number but not a class."""
        kind = next(k for k, v in self.classes.items() if v == t["cls"]); x0, y0, x1, y1 = (int(v) for v in (math.floor(t["box"][0]), math.floor(t["box"][1]), math.ceil(t["box"][2]), math.ceil(t["box"][3]))); return (ids[:, x0:x1] == t["id"]) & (sem[:, x0:x1] == kind), x0, y0, y1
    # ---- formats
    def _to_coco(self, s, file, W, H, things, masks, c, frame):
        d = self._coco.setdefault(s["split"], dict(images=[], annotations=[])); n = len(d["images"]) + 1; d["images"].append(dict(id=n, file_name=file.split("/", 2)[2], width=W, height=H, frame=frame, scene=s["name"], camera=self.labels[c], weather=s["weather"]))
        for t, (m, x0, _, _) in zip(things, masks):
            y = np.array(t["center"]) - [self.env.camera_list[c][a] for a in "xyz"]; ry = math.remainder(-(t["yaw"] - math.radians(self.env.camera_list[c]["yaw"])) - math.pi / 2, 2 * math.pi); x = t["box"]
            d["annotations"].append(dict(id=len(d["annotations"]) + 1, image_id=n, category_id=list(self.classes.values()).index(t["cls"]) + 1, bbox=[x[0], x[1], round(x[2] - x[0], 1), round(x[3] - x[1], 1)], area=int(m.sum()), iscrowd=0, segmentation=rle(m, x0, W), track_id=t["id"], visibility=t["visibility"], distance=t["distance"], speed=t["speed"], box3d=dict(center=_r(y @ self._R[c]), size=t["size"], rotation_y=round(ry, 4))))
    def _to_yolo(self, s, file, W, H, things, masks):
        rows = []; names = list(self.classes.values())
        for i, t in enumerate(things):
            x0, y0, x1, y1 = t["box"]; v = [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
            if "yolo_seg" in self.formats:
                m, a, b, e = masks[i]; p = _outlines(m[b:e], a, b, W, H)
                if p is None: continue
                v = p.reshape(-1)
            rows.append(" ".join([str(names.index(t["cls"])), *(f"{x:.6f}" for x in v)]))
        with open(self._path("labels", *file.split("/")[1:]).rsplit(".", 1)[0] + ".txt", "w", newline="\n") as f: f.write("\n".join(rows) + ("\n" if rows else ""))
    def _kitti_rows(self, things, c):
        """Objects of a picture as lines of KITTI, each with its object."""
        k = self.env.camera_list[c]; R = self._R[c]; place = np.array([k["x"], k["y"], k["z"]]); turn = math.radians(k["yaw"])
        for t in things:
            kind = _KITTI.get(next(q for q, v in self.classes.items() if v == t["cls"]))
            if not kind: continue
            p = (np.array(t["center"]) - [0, 0, t["size"][2] / 2] - place) @ R; ry = math.remainder(-(t["yaw"] - turn) - math.pi / 2, 2 * math.pi); alpha = math.remainder(ry - math.atan2(p[0], p[2]), 2 * math.pi); whole = self._whole(t, c); inside = max(t["full"][2] - t["full"][0], 0) * max(t["full"][3] - t["full"][1], 0)
            cut = 1. if whole is None else max(0., 1 - inside / max((whole[2] - whole[0]) * (whole[3] - whole[1]), 1.)); hidden = 0 if t["visibility"] >= .8 else 1 if t["visibility"] >= .4 else 2; l, b, h = t["size"]
            yield t, f"{kind} {cut:.2f} {hidden} {alpha:.2f} {t['full'][0]:.2f} {t['full'][1]:.2f} {t['full'][2]:.2f} {t['full'][3]:.2f} {h:.2f} {b:.2f} {l:.2f} {p[0]:.2f} {p[1]:.2f} {p[2]:.2f} {ry:.2f}"
    def _kitti_calib(self, c):
        k = self.env.camera_list[c]; R = self._R[c]; place = np.array([k["x"], k["y"], k["z"]]); P = " ".join(f"{v:.12e}" for v in np.concatenate([np.array(self._K[c], float), np.zeros((3, 1))], 1).reshape(-1)); lidar = self.env.lidars[0] if self.env.lidars else None; top = np.array([lidar["x"], lidar["y"], lidar["z"]]) if lidar else place; A = _axes(lidar) if lidar else np.eye(3); T = np.concatenate([R.T @ A, (R.T @ (top - place))[:, None]], 1)
        return "".join(f"P{i}: {P}\n" for i in range(4)) + "R0_rect: " + " ".join(f"{v:.12e}" for v in np.eye(3).reshape(-1)) + "\nTr_velo_to_cam: " + " ".join(f"{v:.12e}" for v in T.reshape(-1)) + "\nTr_imu_to_velo: " + " ".join(f"{v:.12e}" for v in np.concatenate([A.T, -(A.T @ top)[:, None]], 1).reshape(-1)) + "\n"
    def _to_kitti(self, s, rgb, W, H, things, c, obs, w):
        n = sum(map(len, self._kitti.values())); name = f"{n:06d}"; self._kitti[s["split"]].append(name); rows = [r for _, r in self._kitti_rows(things, c)]; self._picture(f"kitti/training/image_2/{name}.png", rgb)
        with open(self._path("kitti", "training", "label_2", name + ".txt"), "w", newline="\n") as f: f.write("\n".join(rows) + ("\n" if rows else ""))
        with open(self._path("kitti", "training", "calib", name + ".txt"), "w", newline="\n") as f: f.write(self._kitti_calib(c))
        if self.env.lidars: p = obs["lidar"]; p = _host((p[0] if isinstance(p, list) else p)[w]); p = p[p[:, :3].any(1)]; p.astype(np.float32).tofile(self._path("kitti", "training", "velodyne", name + ".bin"))
    def _whole(self, t, c):
        """The rectangle of the whole box, also beyond the picture. None: it reaches behind the camera."""
        k = self.env.camera_list[c]; q = _cam.corners(np.array([0] * 11 + t["center"] + t["size"] + [t["yaw"]])); p = (q - [k["x"], k["y"], k["z"]]) @ self._R[c]
        if p[:, 2].min() < .1: return None
        x, y = p[:, 0] / p[:, 2] * k["focal"][0] + k["center"][0], p[:, 1] / p[:, 2] * k["focal"][1] + k["center"][1]; return x.min(), y.min(), x.max(), y.max()
    def _nusc_sample(self, row, R, at, pictures, obs, w):
        """The frames of nuScenes: the car's has its origin on the road below the rear axle; a LiDAR has x to its right, y forward and z up, and leans as it is mounted."""
        from .rigs import AXLE; axle = np.array([AXLE, 0., 0.]); aside = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]).T; data = []; seen = {}; stamp = 1_600_000_000_000_000 + int(row["scene"][-5:]) * 1_000_000_000 + round(row["time"] * 1e6)
        for c, (cam, rgb) in enumerate(zip(row["cameras"], pictures)):
            ch = cam["label"]; file = f"samples/{ch}/{row['frame']}__{ch}__{stamp}.jpg"; self._picture("nuscenes/" + file, rgb); data.append((ch, "camera", file, cam["height"], cam["width"], (np.array(cam["place"]) - axle).tolist(), self._R[c], cam["K"]))
            for t in cam["objects"]:
                if _NUSC[next(q for q, v in CLASSES.items() if v == t["cls"])] and (t["id"] not in seen or t["visibility"] > seen[t["id"]]["visibility"]): seen[t["id"]] = t
        hits = {}
        for i, l in enumerate(self.env.lidars):
            p, tag = obs["lidar"], obs["lidar_tag"]; p, tag = (_host((a[i] if isinstance(a, list) else a)[w]) for a in (p, tag)); ring = _layout(l)["ring"]; top = np.array([l["x"], l["y"], l["z"]]) - axle; L = _axes(l) @ aside; ok = p[:, :3].any(1); ch = l.get("label") or ("LIDAR_TOP" if i == 0 else f"LIDAR_{i}"); file = f"samples/{ch}/{row['frame']}__{ch}__{stamp}.pcd.bin"
            np.concatenate([p[ok, :3] @ aside, p[ok, 3:4] * 255, ring[ok, None]], 1).astype(np.float32).tofile(self._path("nuscenes", *file.split("/"))); data.append((ch, "lidar", file, 0, 0, top.tolist(), L, []))
            for k, n in zip(*np.unique(tag[ok, 1], return_counts=True)): hits[int(k)] = hits.get(int(k), 0) + int(n)
        bare = lambda t: {**t, "size": [t["size"][0], round(t["size"][1] - self.env._mirrors(t["size"]), 2), t["size"][2]]}      # the rules of nuScenes leave the mirrors out of the box
        return dict(frame=row["frame"], stamp=stamp, R=R, at=at, pose=at + R @ axle, axle=axle, data=data, objects=[bare(t) for t in seen.values()], hits=hits, views=[[bare(t) for t in c["objects"]] for c in row["cameras"]])
    def _nusc_scene(self, s):
        T = self._nusc.setdefault(s["split"], {k: [] for k in ("sample", "sample_data", "ego_pose", "sample_annotation", "instance", "scene", "log", "calibrated_sensor", "sensor")}); S = s["samples"]; name = s["name"]; tok = [_token("sample", q["frame"]) for q in S]; near = lambda v, i: v[i] if 0 <= i < len(v) else ""
        T["log"].append(dict(token=_token("log", name), logfile=name, vehicle="streetloom", date_captured="2020-01-01", location="streetloom")); T["scene"].append(dict(token=_token("scene", name), log_token=_token("log", name), nbr_samples=len(S), first_sample_token=tok[0], last_sample_token=tok[-1], name="scene-" + name, description=", ".join([s["weather"], *([str(s["scenario"])] if s["scenario"] else []), *(e["event"] for e in s["events"])]))); tracks = {}
        for i, q in enumerate(S):
            T["sample"].append(dict(token=tok[i], timestamp=q["stamp"], prev=near(tok, i - 1), next=near(tok, i + 1), scene_token=_token("scene", name)))
            for ch, kind, file, h, w, place, R, K in q["data"]:
                sensor, calib = _token("sensor", ch), _token("calib", ch, name)
                if all(v["token"] != sensor for v in T["sensor"]): T["sensor"].append(dict(token=sensor, channel=ch, modality=kind))
                if i == 0: T["calibrated_sensor"].append(dict(token=calib, sensor_token=sensor, translation=_r(place, 6), rotation=quaternion(R), camera_intrinsic=K))
                data = lambda j: _token("data", S[j]["frame"], ch) if 0 <= j < len(S) else ""; pose = data(i); T["ego_pose"].append(dict(token=pose, timestamp=q["stamp"], rotation=quaternion(q["R"]), translation=_r(q["pose"], 5)))
                T["sample_data"].append(dict(token=data(i), sample_token=tok[i], ego_pose_token=pose, calibrated_sensor_token=calib, timestamp=q["stamp"], fileformat="jpg" if kind == "camera" else "pcd", is_key_frame=True, height=h, width=w, filename=file, prev=data(i - 1), next=data(i + 1)))
            for t in q["objects"]: tracks.setdefault(t["id"], []).append((i, t))
        for k, v in tracks.items():
            one = _token("instance", name, k); ann = [_token("annotation", S[i]["frame"], k) for i, _ in v]; T["instance"].append(dict(token=one, category_token=_token("category", "human.pedestrian.child" if v[0][1].get("age") == "child" else _NUSC[next(q for q, c in CLASSES.items() if c == v[0][1]["cls"])]), nbr_annotations=len(v), first_annotation_token=ann[0], last_annotation_token=ann[-1]))
            for j, (i, t) in enumerate(v):
                q = S[i]; what = _doing(t); see = t["visibility"]
                T["sample_annotation"].append(dict(token=ann[j], sample_token=tok[i], instance_token=one, visibility_token=str(1 + (see > .4) + (see > .6) + (see > .8)), attribute_tokens=[_token("attribute", what)], translation=_r(q["R"] @ np.array(t["center"]) + q["at"], 4), size=[t["size"][1], t["size"][0], t["size"][2]], rotation=quaternion(q["R"] @ turned(t["yaw"])), prev=near(ann, j - 1), next=near(ann, j + 1), num_lidar_pts=q["hits"].get(k, 0), num_radar_pts=0))
        if "mmdet3d" in self.formats: self._mmdet3d(S, tok, tracks, self._infos.setdefault(s["split"], []))
    def _mmdet3d(self, S, tok, tracks, out):
        """Boxes are given in the frame of the first LiDAR (x to its right, y forward, z up), or of the car if there is none (x forward, y left, z up, from the road below the rear axle)."""
        fast = {}; full = lambda R, t: np.concatenate([np.concatenate([np.asarray(R, float), np.reshape(t, (3, 1))], 1), [[0., 0, 0, 1]]]); kind = lambda t: "pedestrian" if t["cls"] == "person" else t["cls"]
        for k, v in tracks.items():      # speed over the ground from where it was and will be, as the tools of nuScenes do
            w = [S[i]["R"] @ np.array(t["center"]) + S[i]["at"] for i, t in v]
            for j, (i, _) in enumerate(v):
                a, b = max(j - 1, 0), min(j + 1, len(v) - 1); dt = (S[v[b][0]]["stamp"] - S[v[a][0]]["stamp"]) / 1e6; fast[i, k] = S[i]["R"].T @ ((w[b] - w[a]) / dt) if 0 < dt < 1.5 * (b - a) else np.full(3, np.nan)
        for i, q in enumerate(S):
            lidar = next((d for d in q["data"] if d[1] == "lidar"), None); top, L = (np.array(lidar[5]), lidar[6]) if lidar else (np.zeros(3), np.eye(3)); into = lambda t: L.T @ (np.array(t["center"]) - q["axle"] - top); faces = lambda t: math.atan2(*(L.T @ [math.cos(t["yaw"]), math.sin(t["yaw"]), 0.])[1::-1]); base = lambda f: f.split("/")[-1]
            info = dict(sample_idx=len(out), token=tok[i], timestamp=q["stamp"] / 1e6, ego2global=full(q["R"], q["pose"]).tolist(), images={}, instances=[], cam_instances={})
            if lidar: info["lidar_points"] = dict(num_pts_feats=5, lidar_path=base(lidar[2]), lidar2ego=full(L, top).tolist())
            for t in q["objects"]:
                n = q["hits"].get(t["id"], 0); label = _DET3D.index(kind(t)); info["instances"].append(dict(bbox_label=label, bbox_label_3d=label, bbox_3d=[*_r(into(t), 4), *t["size"], round(faces(t), 4)], velocity=(L.T @ fast[i, t["id"]])[:2].tolist(), num_lidar_pts=n, num_radar_pts=0, bbox_3d_isvalid=n > 0 or not lidar))
            for c, (ch, _, file, h, w, place, R, K) in enumerate(d for d in q["data"] if d[1] == "camera"):
                info["images"][ch] = dict(img_path=base(file), height=h, width=w, cam2img=K, sample_data_token=_token("data", q["frame"], ch), timestamp=q["stamp"] / 1e6, cam2ego=full(R, place).tolist(), lidar2cam=full(R.T @ L, R.T @ (top - place)).tolist()); mine = info["cam_instances"][ch] = []; turn = math.atan2(R[1, 2], R[0, 2])
                for t in q["views"][c]:
                    p = (np.array(t["center"]) - q["axle"] - place) @ R
                    if kind(t) not in _DET3D or p[2] <= 0: continue
                    v = fast.get((i, t["id"]), np.full(3, np.nan)) @ R; l, b, z = t["size"]; label = _DET3D.index(kind(t)); at = np.array(K) @ p / p[2]
                    mine.append(dict(bbox=t["full"], bbox_label=label, bbox_label_3d=label, bbox_3d=[*_r(p, 4), l, z, b, round(math.remainder(-(t["yaw"] - turn) - math.pi / 2, 2 * math.pi), 4)], bbox_3d_isvalid=True, velocity=[float(v[0]), float(v[2])], center_2d=_r(at[:2], 2), depth=round(float(p[2]), 4), attr_label=_DET3D_ATTR.index(_doing(t))))
            out.append(info)
    def _finish(self):
        for s, v in self._infos.items():
            import pickle
            with open(self._path("nuscenes", f"nuscenes_infos_{s}.pkl"), "wb") as f: pickle.dump(dict(metainfo=dict(categories={n: i for i, n in enumerate(_DET3D)}, dataset="nuscenes", version=f"v1.0-{s}", info_version="1.1"), data_list=v), f, protocol=4)
        cats = [dict(id=i + 1, name=n, supercategory="traffic" if k < 10 else "person" if k in (12, 13) else "vehicle") for i, (k, n) in enumerate(self.classes.items())]
        for s, d in self._coco.items():
            with open(self._path("annotations", f"instances_{s}.json"), "w") as f: json.dump(dict(info=dict(description="Made with Streetloom", version="1.0"), licenses=[], categories=cats, **d), f)
        if "yolo" in self.formats or "yolo_seg" in self.formats:
            for s in self._sets: os.makedirs(os.path.join(self.folder, "images", s), exist_ok=True)
            with open(self._path("data.yaml"), "w", newline="\n") as f: f.write(f"path: {json.dumps(os.path.abspath(self.folder).replace(os.sep, '/'))}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(self.classes.values())))
        if "kitti" in self.formats:
            for s, v in self._kitti.items():
                with open(self._path("kitti", "ImageSets", s + ".txt"), "w", newline="\n") as f: f.write("\n".join(v) + ("\n" if v else ""))
        for s, T in self._nusc.items():
            rest = dict(category=[dict(token=_token("category", n), name=n, description="") for n in _NUSC_NAMES], attribute=[dict(token=_token("attribute", n), name=n, description="") for n in ("vehicle.moving", "vehicle.stopped", "vehicle.parked", "cycle.with_rider", "cycle.without_rider", "pedestrian.sitting_lying_down", "pedestrian.standing", "pedestrian.moving")],
                        visibility=[dict(token=str(i + 1), level=n, description=f"{n} of the object is visible") for i, n in enumerate(("v0-40", "v40-60", "v60-80", "v80-100"))], map=[dict(token=_token("map", s), log_tokens=[l["token"] for l in T["log"]], category="semantic_prior", filename=f"maps/{_token('map')}.png")])
            for n, v in {**T, **rest}.items():
                with open(self._path("nuscenes", f"v1.0-{s}", n + ".json"), "w") as f: json.dump(v, f)
            _save(self._path("nuscenes", "maps", _token("map") + ".png"), np.zeros((8, 8), np.uint8), 95)
        with open(self._path("dataset.json"), "w") as f: json.dump(dict(classes=list(self.classes.values()), formats=list(self.formats), frames=self.frames * self.env.worlds, scenes=self._sets, cameras=self.labels, every=self.every, dt=self.env.dt), f, indent=1)
    def close(self):
        if self._pool is None: return
        try:
            for s in self._scene:
                if s: self._end(s)
            self._scene = [None] * self.env.worlds
            for x in self._writers: x.finish()
            for j in self._jobs: j.result()
            for a, b in self._links:
                a, b = os.path.join(self.folder, *a.split("/")), self._path(*b.split("/"))
                try: os.link(a, b)
                except OSError: shutil.copyfile(a, b)
            self._finish()
        finally:
            self._pool.shutdown(); self._pool = None
            for f in self._files.values(): f.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()

# ---- questions and answers
_SAY = dict(hit_vehicle="it collides with another vehicle", hit_person="it hits a person", hit_static="it hits something that stands there", off_road="it leaves the road", red_light="it runs a red light", off_route="it leaves its route", trip_end="its trip ends")
def _story(events):
    if not events: return "Nothing unusual: it drives without a collision."
    t = "; ".join(f"after {e['time']:.1f} seconds {_SAY[e['event']]}" for e in events); return t[0].upper() + t[1:] + "."
def _many(n, name): return f"{n if n else 'no'} {name if n == 1 else {'person': 'people', 'bus': 'buses'}.get(name, name + 's')}"
def _where(t, turn=0.): a = math.degrees(math.remainder(math.atan2(t["center"][1], t["center"][0]) - math.radians(turn), 2 * math.pi)); return "straight ahead" if abs(a) < 6 else ("to the left" if a > 0 else "to the right") if abs(a) > 25 else ("ahead, slightly to the left" if a > 0 else "ahead, slightly to the right")
def ask(row, camera, rng, count=6, turn=0.):
    """Questions with answers that follow from what is known about a frame (a row of frames.jsonl), as (category, question, answer). Nothing is asked about what can hardly be seen."""
    cam = row["cameras"][camera]; g = row["ego"]; all_ = cam["objects"]; big = cam["width"] * cam["height"] / 4000; clear = [t for t in all_ if t["pixels"] >= big and t["visibility"] >= .35]; out = []; road = [t for t in clear if t["cls"] in ("car", "truck", "bus", "person", "bicycle", "motorcycle")]
    for n in ("car", "truck", "bus", "person", "bicycle", "motorcycle"):
        v = [t for t in clear if t["cls"] == n]; vague = [t for t in all_ if t["cls"] == n and t not in v]
        if not vague: out.append(("counting", f"How many {dict(person='people', bus='buses').get(n, n + 's')} can be seen?", f"There {'is' if len(v) == 1 else 'are'} {_many(len(v), n)}.")); out.append(("existence", f"Is there a {n} in the picture?", f"{'Yes' if v else 'No'}, there {'is' if len(v) == 1 else 'are'} {_many(len(v), n)}."))
    if road:
        t = min(road, key=lambda t: t["distance"]); out.append(("distance", "What is the nearest clearly visible road user, and how far away is it?", f"A {t['cls']}, about {t['distance']:.0f} metres away, {_where(t, turn)}."))
        t = road[int(rng.integers(len(road)))]; b = [round(v / s, 3) for v, s in zip(t["box"], (cam["width"], cam["height"]) * 2)]; out.append(("grounding", f"What is in the region {b}? Give its class and distance.", f"A {t['cls']}, about {t['distance']:.0f} metres away.")); out.append(("motion", f"Is the {t['cls']} in the region {b} moving?", f"Yes, at about {t['speed'] * 3.6:.0f} km/h." if t["speed"] > .5 else "No, it is standing still."))
        alone = [t for t in road if sum(q["cls"] == t["cls"] for q in all_) == 1]
        if alone: t = alone[int(rng.integers(len(alone)))]; b = [round(v / s, 3) for v, s in zip(t["box"], (cam["width"], cam["height"]) * 2)]; out.append(("grounding", f"Where is the {t['cls']}? Answer with a box [left, top, right, bottom] as shares of the picture.", str(b)))
    sky = {"clear": "It is a clear day.", "morning": "It is a clear morning with a low sun.", "cloudy": "It is overcast and dry.", "sunset": "The sun is setting.", "mist": "It is misty.", "night": "It is night, and dry.", "rain": "It is raining by day.", "night_rain": "It is raining at night.", "after_rain": "It is not raining, but the road is wet.", "storm": "There is heavy rain."}.get(row["weather"])
    if sky: out.append(("scene", "What are the weather and the time of day?", sky))
    red = g["light"] in ("red", "yellow") and 0 <= g["stop_distance"] < 60
    if g["light"] != "none" and any(t["cls"] == "traffic light" for t in all_) and g["stop_distance"] < 60: out.append(("traffic light", "What does the traffic light for this car show?", f"It is {g['light']}."))
    if any(t["cls"] == "person" for t in clear) and all("lying" in t for t in all_ if t["cls"] == "person"): down = [t for t in clear if t["cls"] == "person" and t["lying"]]; out.append(("hazard", "Is anybody lying on the ground?", f"Yes, about {min(t['distance'] for t in down):.0f} metres away, {_where(min(down, key=lambda t: t['distance']), turn)}." if down else "No, everybody who can be seen clearly is on their feet."))
    front = [t for t in road if t["center"][0] > 0 and abs(t["center"][1]) < 1.6 and abs(t["yaw"]) < .6 and t["cls"] != "person"]; lead = min(front, key=lambda t: t["center"][0], default=None); walk = [t for t in road if t["cls"] == "person" and 0 < t["center"][0] < 25 and abs(t["center"][1]) < 2.2 + t["size"][1] / 2]; gap = lead["center"][0] - 2.3 - lead["size"][0] / 2 if lead else 1e9; v = g["speed"]
    if walk: down = any(t.get("lying") for t in walk); child = any(t.get("age") == "child" for t in walk); why = f"Brake: {'someone is lying' if down else 'a child is' if child else 'a person is'} on the road ahead."
    elif lead and gap < max(4., 1.2 * v) and lead["speed"] < v + .5: why = f"Slow down: the {lead['cls']} ahead is only about {max(gap, 0):.0f} metres away."
    elif red: why = f"{'Stay' if v < .5 else 'Slow down and stop'} at the stop line: the traffic light is {g['light']}."
    elif v < .85 * g["speed_limit"] and (not lead or gap > 3 * max(v, 4)): why = "Speed up: the way ahead is free and the car is below the speed limit."
    else: why = "Keep the speed: nothing ahead asks for more or less."
    out.append(("planning", f"The car drives at {v * 3.6:.0f} km/h; the limit is {g['speed_limit'] * 3.6:.0f} km/h. What should it do next, and why?", why)); pick = sorted(rng.permutation(len(out))[:count]); return [out[i] for i in pick]

# ---- searching
class Frames:
    """The frames of a dataset. `rows`: everything about each, as in frames.jsonl."""
    def __init__(self, folder):
        self.folder = folder; self.rows, self.scenes = ([json.loads(l) for l in open(os.path.join(folder, n), encoding="utf8")] for n in ("frames.jsonl", "scenes.jsonl"))
    def find(self, classes=None, nearer=None, farther=None, at_least=1, visibility=0., moving=None, camera=None, weather=None, split=None, scenario=None, event=None, light=None, speed=None, where=None):
        """Frames where all of this holds: `at_least` so many objects of `classes` (a name or several) between `farther` and `nearer` metres, of which this share can be seen, `moving` or not, in one picture;
        `weather`, `split`, `scenario`, `light` (one or several names); `event`: happened since the frame before; `speed`: (least, most) of the car in m/s; `where`: a function of the row."""
        names = lambda v: None if v is None else (v,) if isinstance(v, str) else tuple(v); classes, weather, split, scenario, light, camera, event = map(names, (classes, weather, split, scenario, light, camera, event)); objects = classes is not None or nearer is not None or farther is not None or moving is not None; out = []
        bad = [c for c in classes or () if c not in CLASSES.values()] + [e for e in event or () if e not in EVENTS]
        if bad: raise ValueError(f"unknown name {bad[0]!r}; classes: {tuple(CLASSES.values())}, events: {EVENTS}")
        good = lambda t: (classes is None or t["cls"] in classes) and (nearer is None or t["distance"] <= nearer) and (farther is None or t["distance"] >= farther) and t["visibility"] >= visibility and (moving is None or (t["speed"] > .3) == moving)
        for r in self.rows:
            if any(v is not None and x not in v for v, x in ((weather, r["weather"]), (split, r["split"]), (scenario, r["scenario"]), (light, r["ego"]["light"]))) or event and not set(event) & set(r["events"]) or speed and not speed[0] <= r["ego"]["speed"] <= speed[1]: continue
            if objects and not any(sum(map(good, c["objects"])) >= at_least for c in r["cameras"] if camera is None or c["label"] in camera): continue
            if where is None or where(r): out.append(r)
        return out

def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m streetloom.dataset", description="Makes datasets, and searches in them."); s = p.add_subparsers(dest="do", required=True); m = s.add_parser("make"); f = s.add_parser("find")
    for q in (m, f): q.add_argument("folder")
    m.add_argument("--frames", type=int, default=100, help="how many frames each world gives"); m.add_argument("--formats", default="coco,yolo"); m.add_argument("--every", type=int, default=10); m.add_argument("--scene", type=int, default=20, help="frames until a scene ends"); m.add_argument("--worlds", type=int, default=1); m.add_argument("--cameras", default="front"); m.add_argument("--rig"); m.add_argument("--size", default="1280x720"); m.add_argument("--lidar"); m.add_argument("--weather", default="random"); m.add_argument("--map"); m.add_argument("--scenario", help="a name from streetloom.scenario, or all"); m.add_argument("--seed", type=int, default=0); m.add_argument("--val", type=float, default=.2); m.add_argument("--vehicles", type=int, default=60); m.add_argument("--pedestrians", type=int, default=60); m.add_argument("--worn-paint", type=float, default=0., help="how much of the paint on the road is gone, 0 to 1"); m.add_argument("--case", help="only frames that are hard in this way, see streetloom names hard_cases; --frames counts them"); m.add_argument("--go-on", action="store_true", help="scenes go on after a collision")
    f.add_argument("--class", dest="classes", action="append"); f.add_argument("--nearer", type=float); f.add_argument("--farther", type=float); f.add_argument("--at-least", type=int, default=1); f.add_argument("--weather", action="append"); f.add_argument("--event", action="append"); f.add_argument("--scenario", action="append"); f.add_argument("--split"); f.add_argument("--light")
    a = p.parse_args(argv)
    if a.do == "find":
        r = Frames(a.folder).find(a.classes, a.nearer, a.farther, a.at_least, weather=a.weather, event=a.event, scenario=a.scenario, split=a.split, light=a.light)
        for x in r: print(x["cameras"][0]["file"])
        print(f"{len(r)} frames", file=sys.stderr); return
    from . import make, scenario; formats = tuple(a.formats.split(",")); w, h = map(int, a.size.split("x")); k = dict(rig=a.rig) if a.rig else dict(cameras=a.cameras, width=w, height=h)
    if a.lidar: k["lidar"] = True if a.lidar == "yes" else a.lidar
    if a.case:
        if a.scenario or a.worlds > 1 or a.go_on: p.error("--case chooses the scenario itself, and drives one world")
        k.update({n: v for n, v in dict(map=a.map, worn_paint=a.worn_paint).items() if v}); k.update({} if a.weather == "random" else dict(weather=a.weather)); print(f"{hard.generate(a.folder, a.case, a.frames, formats, seed=a.seed, dataset=dict(val=a.val), **k)} frames", file=sys.stderr); return
    story = scenario.pick() if a.scenario == "all" else getattr(scenario, a.scenario) if a.scenario else None
    env = make(worlds=a.worlds, device="cpu", outputs=OUTPUTS, weather=a.weather, map=a.map, scenario=story, vehicles=a.vehicles, pedestrians=a.pedestrians, max_steps=a.scene * a.every, auto_reset=not a.go_on, worn_paint=a.worn_paint, **k)
    with env, Dataset(a.folder, env, formats, every=a.every, val=a.val) as d:
        env.reset(seed=a.seed)
        for i in range(a.frames * a.every):
            if a.go_on and i and i % (a.scene * a.every) == 0: env.reset()
            d.step()
            if (i + 1) % (a.every * 20) == 0: print(f"{(i + 1) // a.every} of {a.frames} frames", file=sys.stderr)
if __name__ == "__main__": main()

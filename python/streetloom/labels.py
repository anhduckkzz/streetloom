"""Label formats of well-known data sets for pictures, as writers that `streetloom.Dataset` calls. Each is a class with
    needs             the outputs it cannot do without
    picture(p)        called for every picture; `p` is a Pic
    frame(f)          called once a frame, after its pictures; `f` is a Frame
    scene(s)          called when a scene ends
    finish()          called at the end
A plugin adds its own: `labels.WRITERS["mine"] = Mine`. Everything lies in a folder with the name of the format."""
import csv, functools, json, math, os
import numpy as np
from . import cameras as _cam, roads
from ._rangers import axes as _axes
from .hdmap import beside, resample

# Our classes in the numbers of Cityscapes. `boat` is "dynamic", street furniture "static", water has no class there.
CITY = {1: 7, 2: 8, 3: 11, 4: 12, 5: 13, 6: 17, 7: 19, 8: 20, 9: 21, 10: 22, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28, 18: 32, 19: 33, 20: 4, 21: 5, 24: 7, 26: 15, 28: 14}
CITY_NAMES = {0: ("unlabeled", (0, 0, 0)), 4: ("static", (0, 0, 0)), 5: ("dynamic", (111, 74, 0)), 7: ("road", (128, 64, 128)), 8: ("sidewalk", (244, 35, 232)), 11: ("building", (70, 70, 70)), 12: ("wall", (102, 102, 156)), 13: ("fence", (190, 153, 153)), 14: ("guard rail", (180, 165, 180)), 15: ("bridge", (150, 100, 100)), 17: ("pole", (153, 153, 153)), 19: ("traffic light", (250, 170, 30)), 20: ("traffic sign", (220, 220, 0)), 21: ("vegetation", (107, 142, 35)), 22: ("terrain", (152, 251, 152)), 23: ("sky", (70, 130, 180)), 24: ("person", (220, 20, 60)), 25: ("rider", (255, 0, 0)), 26: ("car", (0, 0, 142)), 27: ("truck", (0, 0, 70)), 28: ("bus", (0, 60, 100)), 32: ("motorcycle", (0, 0, 230)), 33: ("bicycle", (119, 11, 32))}
TRAIN = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 32: 17, 33: 18}
THINGS = (12, 13, 14, 15, 16, 18, 19)          # classes of `semantic` that are counted one by one
SIGN_NAMES = {  # our type: number in GTSRB and GTSDB, code in TT100K, name in MTSD. None: that set has no such class
    "speed_limit_30": (1, "pl30", "regulatory--maximum-speed-limit-30--g1"), "speed_limit_40": (None, "pl40", "regulatory--maximum-speed-limit-40--g1"), "speed_limit_50": (2, "pl50", "regulatory--maximum-speed-limit-50--g1"), "stop": (14, "ps", "regulatory--stop--g1"), "yield": (13, "pg", "regulatory--yield--g1"), "no_entry": (17, "pne", "regulatory--no-entry--g1"),
    "no_parking": (None, "pn", "regulatory--no-parking--g1"), "one_way": (None, "io", "other-sign"), "parking": (None, "io", "information--parking--g1"), "pedestrian_crossing": (None, "ip", "information--pedestrians-crossing--g1")}
VISTAS = {  # number in version 2.0 of Mapillary Vistas: name, colour, counted one by one
    2: None, 5: ("Fence", (190, 153, 153), 0), 6: ("Guard Rail", (180, 165, 180), 0), 12: ("Wall", (102, 102, 156), 0), 21: ("Road", (128, 64, 128), 0), 24: ("Sidewalk", (244, 35, 232), 0), 26: ("Bridge", (150, 100, 100), 0), 27: ("Building", (70, 70, 70), 0), 30: ("Person", (220, 20, 60), 1), 32: ("Bicyclist", (255, 0, 0), 1), 35: ("Lane Marking - Dashed Line", (255, 255, 255), 0), 36: ("Lane Marking - Straight Line", (255, 255, 255), 0), 38: ("Lane Marking - Ambiguous", (250, 170, 28), 0), 39: ("Lane Marking - Arrow (Left)", (250, 170, 26), 1), 42: ("Lane Marking - Arrow (Split Left or Straight)", (250, 170, 22), 1),
    44: ("Lane Marking - Arrow (Straight)", (250, 170, 20), 1), 45: ("Lane Marking - Crosswalk", (255, 255, 255), 1), 51: ("Lane Marking - Stop Line", (255, 255, 255), 0), 61: ("Sky", (70, 130, 180), 0), 63: ("Terrain", (152, 251, 152), 0), 64: ("Vegetation", (107, 142, 35), 0), 65: ("Water", (0, 170, 30), 0), 85: ("Pole", (153, 153, 153), 0), 90: ("Traffic Light - General (Single)", (250, 170, 30), 1), 97: ("Traffic Sign (Back)", (192, 192, 192), 1), 100: ("Traffic Sign (Front)", (220, 220, 0), 1), 105: ("Bicycle", (119, 11, 32), 1), 106: ("Boat", (150, 0, 255), 1), 107: ("Bus", (0, 60, 100), 1), 108: ("Car", (0, 0, 142), 1), 110: ("Motorcycle", (0, 0, 230), 1), 114: ("Truck", (0, 0, 70), 1), 122: ("Static", (111, 111, 0), 0), 123: ("Unlabeled", (0, 0, 0), 0)}; del VISTAS[2]
_VISTAS = {1: 21, 2: 24, 3: 27, 4: 12, 5: 5, 6: 85, 7: 90, 8: 97, 9: 64, 10: 63, 11: 61, 12: 30, 13: 32, 14: 108, 15: 114, 16: 107, 18: 110, 19: 105, 20: 122, 21: 106, 23: 65, 24: 38, 26: 26, 28: 6}
CONVENTION = {"tusimple": dict(line="middle", hidden=True), "culane": dict(line="middle", hidden=True), "llamas": dict(line="middle", hidden=False), "bdd100k": dict(line="middle", hidden=True)}

def table(m, size=256, other=0, kind=np.uint8): t = np.full(size, other, kind); t[list(m)] = list(m.values()); return t

class Pic:
    """One picture with all that is known about it. What takes time is worked out when it is asked for."""
    def __init__(self, ds, shot, c, obs, rgb, things, ids, sem, name, file):
        self.ds, self.shot, self.index, self.camera, self.rgb, self.things, self.ids, self.sem, self.name, self.file = ds, shot, c, ds.env.camera_list[c], rgb, things, ids, sem, name, file; self.label = ds.labels[c]; self.split = shot.scene["split"]; self.H, self.W = rgb.shape[:2]; self._obs = obs
    def output(self, n): a = self._obs[n]; w = self.shot.world.index; from .dataset import _host; return _host(a[self.index][w] if isinstance(a, list) else a[w, self.index])
    @functools.cached_property
    def depth(self): return self.output("depth")
    @property
    def view(self): return self.shot.view
    @functools.cached_property
    def masks(self): return [self.ds._mask(self.ids, self.sem, t) for t in self.things]
    @functools.cached_property
    def marks(self): return roads.mark_image(self.camera, self.depth, self.sem, self.view)
    @functools.cached_property
    def area(self): return roads.drivable(self.camera, self.depth, self.sem, self.view)
    def lanes(self, name): k = {**CONVENTION[name], **self.ds.convention}; return roads.detect(self.camera, self.view, self.depth, **k)
    @functools.cached_property
    def segments(self):
        """Every pixel belongs to one of these: class, number (0: not counted) and mask. Things first, then what is only an area."""
        key = np.where(np.isin(self.sem, THINGS), (self.ids.astype(np.int64) + 1) << 8, 0) + self.sem; u, inv = np.unique(key, return_inverse=True); return [(int(k & 255), int(k >> 8) - 1 if k >> 8 else 0) for k in u], inv.reshape(key.shape)
class Frame:
    """What the pictures of one moment share. `row` is the row of frames.jsonl, `scene` what the data set knows about the scene, `place` and `turn` where the car stands."""
    def __init__(self, ds, world, scene, place, turn, time): self.ds, self.world, self.scene, self.place, self.turn, self.time, self.number, self.row, self.pictures = ds, world, scene, place, turn, time, scene["frames"], None, []
    def lidar(self, i): from .dataset import _host; p = self.obs["lidar"]; p = _host((p[i] if isinstance(p, list) else p)[self.world.index]); return p[p[:, :3].any(1)]
    @functools.cached_property
    def view(self): return self.ds.env.map.around(self.world.ego, self.ds.map_radius)

class Writer:
    needs = (); name = ""
    def __init__(self, ds): self.ds = ds
    def picture(self, p): pass
    def frame(self, f): pass
    def scene(self, s): pass
    def finish(self): pass
    # ---- files
    def path(self, *p): return self.ds._path(self.name, *(q for n in p for q in str(n).split("/")))
    def text(self, name, text):
        with open(self.path(name), "w", encoding="utf8", newline="\n") as f: f.write(text)
    def json(self, name, v, **k): self.text(name, json.dumps(v, default=lambda o: o.item(), **k))
    def image(self, name, a): self.ds._picture(f"{self.name}/{name}", np.ascontiguousarray(a))
    def same(self, name, p):
        """The picture once more under another name, without using space twice where the disk can do that."""
        if name.rsplit(".", 1)[-1] == p.file.rsplit(".", 1)[-1]: self.ds._links.append((p.file, f"{self.name}/{name}"))
        else: self.image(name, p.rgb)
def _box(t): return [max(0, math.floor(t["box"][0])), max(0, math.floor(t["box"][1])), math.ceil(t["box"][2]), math.ceil(t["box"][3])]
def _cut(t, W, H): return t["full"][0] <= 0 or t["full"][1] <= 0 or t["full"][2] >= W or t["full"][3] >= H

class VOC(Writer):
    name = "voc"; needs = ("semantic", "instance")
    def __init__(self, ds):
        super().__init__(ds); self.sets = {"train": [], "val": []}; p = []
        for i in range(256):
            c, r = i, [0, 0, 0]
            for b in range(8): r = [v | (c >> k & 1) << 7 - b for k, v in enumerate(r)]; c >>= 3
            p += r
        self.colors = p
    def picture(self, p):
        from PIL import Image
        self.sets[p.split].append(p.name); self.same(f"JPEGImages/{p.name}.{self.ds.image}", p); cls, obj = np.zeros((2, p.H, p.W), np.uint8); out = ""
        for k, (t, (m, x0, _, _)) in enumerate(zip(p.things, p.masks)):
            b = _box(t); cls[:, x0:x0 + m.shape[1]][m] = list(self.ds.classes.values()).index(t["cls"]) + 1; obj[:, x0:x0 + m.shape[1]][m] = k % 254 + 1
            out += f"\t<object>\n\t\t<name>{t['cls']}</name>\n\t\t<pose>Unspecified</pose>\n\t\t<truncated>{int(_cut(t, p.W, p.H))}</truncated>\n\t\t<occluded>{int(t['visibility'] < .8)}</occluded>\n\t\t<difficult>{int(t['visibility'] < .25 or t['pixels'] < 150)}</difficult>\n\t\t<bndbox>\n\t\t\t<xmin>{b[0] + 1}</xmin>\n\t\t\t<ymin>{b[1] + 1}</ymin>\n\t\t\t<xmax>{b[2]}</xmax>\n\t\t\t<ymax>{b[3]}</ymax>\n\t\t</bndbox>\n\t</object>\n"
        self.text(f"Annotations/{p.name}.xml", f"<annotation>\n\t<folder>voc</folder>\n\t<filename>{p.name}.{self.ds.image}</filename>\n\t<source>\n\t\t<database>Streetloom</database>\n\t</source>\n\t<size>\n\t\t<width>{p.W}</width>\n\t\t<height>{p.H}</height>\n\t\t<depth>3</depth>\n\t</size>\n\t<segmented>1</segmented>\n{out}</annotation>\n")
        for d, a in (("SegmentationClass", cls), ("SegmentationObject", obj)): i = Image.fromarray(a); i.putpalette(self.colors); i.save(self.path(d, p.name + ".png"))
    def finish(self):
        for d in ("Main", "Segmentation"):
            for s, v in {**self.sets, "trainval": self.sets["train"] + self.sets["val"]}.items(): self.text(f"ImageSets/{d}/{s}.txt", "".join(n + "\n" for n in v))

class Cityscapes(Writer):
    """Each camera is a "city", each scene a sequence."""
    name = "cityscapes"; needs = ("semantic", "instance"); T = table(CITY); TR = table({k: TRAIN.get(v, 255) for k, v in CITY.items()}, other=255); C = np.zeros((256, 3), np.uint8)
    for k, v in CITY_NAMES.items(): C[k] = v[1]
    def picture(self, p):
        city = "".join(ch for ch in (self.ds.name + p.label).lower() if ch.isalnum()); n = f"{p.split}/{city}/{city}_{p.shot.scene['index']:06d}_{p.shot.number:06d}"; lab = self.T[p.sem]; ins = lab.astype(np.uint16); count = {}; parts, at = p.segments
        for i, (c, k) in enumerate(parts):
            if c in THINGS and k >= 0: q = count.setdefault(c, 0); count[c] += 1; ins[at == i] = CITY[c] * 1000 + min(q, 999)
        self.image(f"leftImg8bit/{n}_leftImg8bit.png", p.rgb); f = f"gtFine/{n}_gtFine_"; self.image(f + "labelIds.png", lab); self.image(f + "instanceIds.png", ins); self.image(f + "labelTrainIds.png", self.TR[p.sem]); self.image(f + "color.png", self.C[lab]); k = p.camera; e = p.shot.row_ego
        self.json(f"camera/{n}_camera.json", dict(intrinsic=dict(fx=k["focal"][0], fy=k["focal"][1], u0=k["center"][0], v0=k["center"][1]), extrinsic=dict(baseline=0., pitch=math.radians(-k["pitch"]), roll=math.radians(k["roll"]), yaw=math.radians(k["yaw"]), x=k["x"], y=k["y"], z=k["z"])))
        self.json(f"vehicle/{n}_vehicle.json", dict(speed=e["speed"], yawRate=e["yaw_rate"], heading=round(math.degrees(e["yaw"]), 3), latitude=0., longitude=0.))
        try: import cv2
        except ImportError: return
        out = []
        for i, (c, _) in enumerate(parts):
            if not CITY.get(c): continue
            m = (at == i).astype(np.uint8)
            for q in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                if len(q) > 2: out.append((c in THINGS, -float(cv2.contourArea(q)), dict(label=CITY_NAMES[CITY[c]][0], polygon=q[:, 0].tolist())))
        self.json(f + "polygons.json", dict(imgHeight=p.H, imgWidth=p.W, objects=[o[2] for o in sorted(out, key=lambda o: o[1])]))

class Panoptic(Writer):
    name = "coco_panoptic"; needs = ("semantic", "instance")
    def __init__(self, ds): super().__init__(ds); self.d = {}
    def picture(self, p):
        d = self.d.setdefault(p.split, dict(images=[], annotations=[])); n = len(d["images"]) + 1; parts, at = p.segments; ids, rows = np.zeros(len(parts), np.int64), []
        order = np.argsort(at.reshape(-1), kind="stable"); ends = np.cumsum(np.bincount(at.reshape(-1), minlength=len(parts)))
        for i, (c, k) in enumerate(parts):
            if not CITY.get(c): continue
            if c == 24 and any(q[0] == 1 for q in parts): ids[i] = 1 + next(j for j, q in enumerate(parts) if q[0] == 1); continue      # paint is part of the road
            ids[i] = i + 1
        im = ids[at]
        for i, (c, k) in enumerate(parts):
            if ids[i] != i + 1: continue
            at_ = np.concatenate([order[ends[j] - (ends[j] - (ends[j - 1] if j else 0)):ends[j]] for j in np.flatnonzero(ids == i + 1)]); y, x = np.divmod(at_, p.W); rows.append(dict(id=i + 1, category_id=CITY[c], area=len(at_), bbox=[int(x.min()), int(y.min()), int(x.max() - x.min() + 1), int(y.max() - y.min() + 1)], iscrowd=0, track_id=k if c in THINGS else 0))
        self.image(f"annotations/panoptic_{p.split}/{p.name}.png", np.stack([im & 255, im >> 8 & 255, im >> 16], -1).astype(np.uint8)); self.same(f"{p.split}/{p.name}.{self.ds.image}", p)
        d["images"].append(dict(id=n, file_name=f"{p.name}.{self.ds.image}", width=p.W, height=p.H)); d["annotations"].append(dict(image_id=n, file_name=p.name + ".png", segments_info=rows))
    def finish(self):
        cats = [dict(id=k, name=v[0], supercategory="thing" if k in (24, 25, 26, 27, 28, 33) else "stuff", isthing=int(k in (24, 25, 26, 27, 28, 33)), color=list(v[1])) for k, v in CITY_NAMES.items() if k]
        for s, d in self.d.items(): self.json(f"annotations/panoptic_{s}.json", dict(info=dict(description="Made with Streetloom", version="1.0"), licenses=[], categories=cats, **d))

_SKY = {"clear": ("clear", "daytime"), "morning": ("clear", "dawn/dusk"), "cloudy": ("overcast", "daytime"), "sunset": ("partly cloudy", "dawn/dusk"), "mist": ("foggy", "daytime"), "night": ("clear", "night"), "rain": ("rainy", "daytime"), "night_rain": ("rainy", "night"), "after_rain": ("overcast", "daytime"), "storm": ("rainy", "daytime")}
_BDD = {"person": "pedestrian"}
class BDD(Writer):
    """Boxes, tracks, instances, semantics, drivable area and lane marks, with the folders of BDD100K. Labels are in the format of Scalabel."""
    name = "bdd100k"; needs = ("semantic", "instance", "depth"); T = Cityscapes.TR; CATS = ("pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
    def __init__(self, ds): super().__init__(ds); self.det, self.lane, self.drive, self.tracks = ({"train": [], "val": []} for _ in range(4)); self.tracks = {}
    def picture(self, p):
        sky, day = _SKY.get(p.shot.scene["weather"], ("undefined", "undefined")); video = f"{p.shot.scene['name']}_{p.label}"; k = p.shot.number; base = dict(name=p.name + "." + self.ds.image, videoName=video, frameIndex=k, timestamp=round(p.shot.time * 1000), attributes=dict(weather=sky, scene="city street", timeofday=day)); rows = []; bits = np.zeros((p.H, p.W, 4), np.uint8); n = 0
        for t, (m, x0, _, _) in zip(p.things, p.masks):
            cat = _BDD.get(t["cls"], t["cls"]); a = dict(occluded=t["visibility"] < .8, truncated=_cut(t, p.W, p.H), trafficLightColor=t.get("color") or "none", crowd=False); b = t["box"]; rows.append(dict(id=str(t["id"]) + ("r" if cat == "rider" else ""), category=cat, attributes=a, manualShape=False, manualAttributes=False, box2d=dict(x1=b[0], y1=b[1], x2=b[2] - 1, y2=b[3] - 1)))
            if cat in self.CATS: n += 1; bits[:, x0:x0 + m.shape[1]][m] = [self.CATS.index(cat) + 1, (a["truncated"] << 3) + (a["occluded"] << 2), n >> 8, n & 255]
        self.det[p.split].append(dict(base, labels=rows)); self.tracks.setdefault((p.split, video), []).append(dict(base, name=f"{video}-{k + 1:07d}.{self.ds.image}", labels=[r for r in rows if r["category"] in self.CATS]))
        self.same(f"images/100k/{p.split}/{p.name}.{self.ds.image}", p); self.same(f"images/track/{p.split}/{video}/{video}-{k + 1:07d}.{self.ds.image}", p); L = "labels/"
        self.image(f"{L}ins_seg/bitmasks/{p.split}/{p.name}.png", bits); self.image(f"{L}sem_seg/masks/{p.split}/{p.name}.png", self.T[p.sem]); area = np.where(p.area == 0, 2, p.area - 1).astype(np.uint8); self.image(f"{L}drivable/masks/{p.split}/{p.name}.png", area)
        poly = []
        try: import cv2
        except ImportError: cv2 = None
        if cv2:
            for v, kind in ((0, "direct"), (1, "alternative")):
                for q in cv2.findContours((area == v).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    if cv2.contourArea(q) > 60: q = cv2.approxPolyDP(q, 1., True)[:, 0]; poly.append(dict(id=f"{p.name}-d{len(poly)}", category=kind, attributes={}, poly2d=[dict(vertices=q.astype(float).tolist(), types="L" * len(q), closed=True)]))
        self.drive[p.split].append(dict(base, labels=poly)); lines, mask = [], np.full((p.H, p.W), 255, np.uint8)
        for l in roads.lane_lines(p.camera, p.view, p.depth, **{**dict(line="middle"), **{q: v for q, v in self.ds.convention.items() if q != "hidden"}}) + _across(p):
            if not l["visible"].any(): continue
            kind = "crosswalk" if l["style"] == "crosswalk" else "road curb" if l["style"] == "curb" else ("double " if l["style"].startswith(("double", "solid_", "dashed_")) else "single ") + l["color"]; dashed = l["style"] in ("dashed", "double_dashed", "dots"); keep = np.ones(len(l["uv"]), bool) if {**CONVENTION["bdd100k"], **self.ds.convention}["hidden"] else l["visible"]; seen = np.flatnonzero(l["visible"]); keep[:seen[0]] = keep[seen[-1] + 1:] = False; q = l["uv"][keep]
            if len(q) < 2: continue
            up = l["style"] in ("crosswalk", "stop") or l["along"] < .7; lines.append(dict(id=f"{p.name}-l{len(lines)}", category=kind, attributes=dict(laneDirection="vertical" if up else "parallel", laneStyle="dashed" if dashed else "solid"), poly2d=[dict(vertices=np.round(q, 2).tolist(), types="L" * len(q), closed=False)])); paint(mask, q, 5, LANES.index(kind) + (dashed << 4) + (up << 5))
        self.lane[p.split].append(dict(base, labels=lines)); self.image(f"{L}lane/masks/{p.split}/{p.name}.png", mask)
    def finish(self):
        for s in self.det:
            if self.det[s]: self.json(f"labels/det_20/det_{s}.json", self.det[s]); self.json(f"labels/lane/polygons/lane_{s}.json", self.lane[s]); self.json(f"labels/drivable/polygons/drivable_{s}.json", self.drive[s])
        for (s, v), d in self.tracks.items(): self.json(f"labels/box_track_20/{s}/{v}.json", d)
LANES = ("crosswalk", "double other", "double white", "double yellow", "road curb", "single other", "single white", "single yellow")
def _across(p):
    """Both long edges of crossings, and stop lines, as lines in the picture."""
    out = []; v = p.view
    for style, q in [("crosswalk", e) for c in v["crossings"] for e in (c["outline"][:2], c["outline"][2:])] + [("stop", (m["points"][[0, 1]] + m["points"][[3, 2]]) / 2) for m in v["marks"] if m["kind"] == "stop_line" and len(m["points"]) == 4]:
        l = roads.see(p.camera, q, p.depth)
        if l: out.append(dict(l, style=style, color="white", along=0.))
    return out
def paint(a, uv, wide, value):
    """A line on a picture of numbers."""
    try: import cv2
    except ImportError:
        from PIL import Image, ImageDraw; i = Image.fromarray(a); ImageDraw.Draw(i).line([tuple(map(float, q)) for q in uv], fill=int(value), width=wide); a[:] = np.asarray(i); return
    cv2.polylines(a, [np.round(np.clip(uv, -1e4, 1e4)).astype(np.int32)], False, int(value), wide)

class Vistas(Writer):
    """Mapillary Vistas 2.0 with its kinds of road markings."""
    name = "mapillary"; needs = ("semantic", "instance", "depth"); T = table(_VISTAS, other=123)
    def picture(self, p):
        a = self.T[p.sem].astype(np.uint16); view = p.view["marks"]; kind = np.array([{"crosswalk": 45, "stop_line": 51}.get(m["kind"]) or {"dashed": 35, "double_dashed": 35, "dots": 35, "left": 39, "straight": 44, "straight_left": 42}.get(m["style"], 36) for m in view] + [38]); on = p.sem == 24; a[on] = kind[p.marks[on]]
        for t, (m, x0, _, _) in zip(p.things, p.masks):
            if t["cls"] == "traffic sign" and t.get("type"): a[:, x0:x0 + m.shape[1]][m] = 100
        key = np.where(on, p.marks + 1, np.where(np.isin(p.sem, (*THINGS, 7, 8)), p.ids.astype(np.int64) + 1, 0)); ins = np.zeros_like(a)
        for c in np.unique(a):
            if VISTAS[int(c)][2]: m = a == c; ins[m] = np.minimum(np.unique(key[m], return_inverse=True)[1].reshape(-1), 255)
        self.image(f"{p.split}/v2.0/labels/{p.name}.png", a.astype(np.uint8)); self.image(f"{p.split}/v2.0/instances/{p.name}.png", a * 256 + ins); self.same(f"{p.split}/images/{p.name}.{self.ds.image}", p)
    def finish(self): self.json("config_v2.0.json", dict(version="2.0", mapping="public", labels=[dict(id=i, readable=VISTAS[i][0], color=list(VISTAS[i][1]), instances=bool(VISTAS[i][2]), evaluate=i != 123) if i in VISTAS else dict(id=i, readable="", color=[0, 0, 0], instances=False, evaluate=False) for i in range(124)]), indent=1)

class MOT(Writer):
    """MOTChallenge: people count, all other objects are there with a 0 in the seventh column. Boxes reach over what is hidden."""
    name = "mot"; CLASS = {"person": 1, "rider": 2, "car": 3, "bicycle": 4, "motorcycle": 5, "truck": 6, "bus": 6}
    def __init__(self, ds): super().__init__(ds); self.open = {}
    def picture(self, p):
        q = f"{p.split}/{p.shot.scene['name']}_{p.label}"; rows, s = self.open.setdefault(q, ([], p)); k = p.shot.number + 1; self.same(f"{q}/img1/{k:06d}.{self.ds.image}", p)
        for t in p.things:
            c = self.CLASS.get(t["cls"]); b = t["full"]
            if c: rows.append(f"{k},{t['id']},{b[0] + 1:.1f},{b[1] + 1:.1f},{b[2] - b[0]:.1f},{b[3] - b[1]:.1f},{int(c == 1)},{c},{t['visibility']:.2f}")
    def scene(self, s):
        for q in [q for q in self.open if q.split("/")[1].startswith(s["name"] + "_")]:
            rows, p = self.open.pop(q); self.text(f"{q}/gt/gt.txt", "".join(r + "\n" for r in rows)); self.text(f"{q}/seqinfo.ini", f"[Sequence]\nname={q.split('/')[1]}\nimDir=img1\nframeRate={round(1 / (self.ds.env.dt * self.ds.every), 3):g}\nseqLength={s['frames']}\nimWidth={p.W}\nimHeight={p.H}\nimExt=.{self.ds.image}\n")

class KittiTracking(Writer):
    """Each camera of each scene is a sequence. The second column is the number of the object."""
    name = "kitti_tracking"; pinhole = True
    def __init__(self, ds): super().__init__(ds); self.of = {}; self.map = {"train": [], "val": []}
    def picture(self, p):
        q = p.shot.scene["name"], p.index
        if q not in self.of: self.of[q] = f"{len(self.of):04d}", []; self.map[p.split].append(self.of[q][0]); self.text(f"training/calib/{self.of[q][0]}.txt", self.ds._kitti_calib(p.index))
        n, rows = self.of[q]; k = p.shot.number; self.image(f"training/image_02/{n}/{k:06d}.png", p.rgb); rows += [f"{k} {t['id']} {r}" for t, r in self.ds._kitti_rows(p.things, p.index)]
        if self.ds.env.lidars: a = p.shot.lidar(0); a.astype(np.float32).tofile(self.path("training", "velodyne", n, f"{k:06d}.bin"))
    def scene(self, s):
        for q in [q for q in self.of if q[0] == s["name"]]: n, rows = self.of[q]; self.text(f"training/label_02/{n}.txt", "".join(r + "\n" for r in rows)); self.of[q] = n, []
    def finish(self):
        for s, v in self.map.items(): self.text(f"ImageSets/{s}.txt", "".join(n + "\n" for n in v))

class KittiRoad(Writer):
    """The road in magenta, the own lane in a picture of its own, all else red."""
    name = "kitti_road"; needs = ("semantic", "depth"); pinhole = True
    def __init__(self, ds): super().__init__(ds); self.n = {"um": 0, "umm": 0, "uu": 0}
    def picture(self, p):
        own = roads.own_lane(p.view)
        if own is None: return
        l = p.view["lanes"][own]; same = sum(bool(l[s] and l[s]["same_direction"]) for s in ("left", "right")); kind = "umm" if same else "um" if any(m["kind"] == "line" and l["id"] in (m["left"], m["right"]) for m in p.view["marks"]) else "uu"; k = self.n[kind]; self.n[kind] += 1
        def gt(m): a = np.zeros((p.H, p.W, 3), np.uint8); a[..., 0] = 255; a[m, 2] = 255; return a
        self.image(f"training/image_2/{kind}_{k:06d}.png", p.rgb); self.image(f"training/gt_image_2/{kind}_road_{k:06d}.png", gt(np.isin(p.sem, (1, 24)))); R = p.ds._R[p.index]; at = R.T @ np.array([p.camera[a] for a in "xyz"]); Q = np.stack([-R.T[:, 1], -R.T[:, 2], R.T[:, 0]], 1).T      # road: right, down, forward, on the ground below the camera
        if kind != "uu": self.image(f"training/gt_image_2/{kind}_lane_{k:06d}.png", gt(p.area == 1))
        T = np.concatenate([Q, [[0], [-p.camera["z"]], [0]]], 1); self.text(f"training/calib/{kind}_{k:06d}.txt", self.ds._kitti_calib(p.index) + "Tr_cam_to_road: " + " ".join(f"{v:.12e}" for v in T.reshape(-1)) + "\n")

class TuSimple(Writer):
    """Up to 5 lanes as x at fixed heights, -2 where there is none. Each frame is the twentieth of a clip; the other nineteen are not written."""
    name = "tusimple"; needs = ("depth",)
    def __init__(self, ds): super().__init__(ds); self.rows = {"train": [], "val": []}
    def picture(self, p):
        d = f"clips/{p.shot.scene['name']}_{p.label}/{p.shot.number:06d}/20.{self.ds.image}"; self.same(d, p); step = 10 * max(1, round(p.H / 720)); at = np.arange(round(p.H * 240 / 720 / step) * step, p.H, step); lanes = p.lanes("tusimple"); lanes = sorted(sorted(lanes, key=lambda l: abs(l["offset"]))[:5], key=lambda l: -l["offset"]); out = []
        for l in lanes:
            x = roads.across(l["uv"], at); x = np.where((x >= 0) & (x < p.W), x, -2)
            if (x != -2).sum() > 1: out.append([int(round(v)) if v == v else -2 for v in x])
        self.rows[p.split].append(json.dumps(dict(lanes=out, h_samples=at.tolist(), raw_file=d)))
    def finish(self):
        for s, v in self.rows.items(): self.text(f"label_data_{s}.json", "".join(r + "\n" for r in v))
class CULane(Writer):
    """Up to four lines, two on each side: `x y` every ten pixels from the bottom up, and a mask in which they are 1 to 4 from the left."""
    name = "culane"; needs = ("depth",)
    def __init__(self, ds): super().__init__(ds); self.rows = {"train": [], "val": []}
    def picture(self, p):
        n = f"driver_{p.label}/{p.shot.scene['name']}.MP4/{p.shot.number:05d}"; self.same(f"{n}.{self.ds.image}", p); L = p.lanes("culane"); left = sorted((l for l in L if l["offset"] > 0), key=lambda l: l["offset"])[:2]; right = sorted((l for l in L if l["offset"] <= 0), key=lambda l: -l["offset"])[:2]; four = [None] * (2 - len(left)) + left[::-1] + right + [None] * (2 - len(right)); mask = np.zeros((p.H, p.W), np.uint8); text = ""; there = []; at = np.arange(p.H - p.H % 10, 0, -10)
        for i, l in enumerate(four):
            x = roads.across(l["uv"], at) if l else np.full(len(at), np.nan); ok = (x >= 0) & (x < p.W); there.append(int(ok.sum() > 1))
            if there[-1]: q = np.stack([x[ok], at[ok]], 1); text += " ".join(f"{a:.3f} {b:g}" for a, b in q) + "\n"; paint(mask, q, max(1, round(16 * p.H / 590)), i + 1)
        self.text(n + ".lines.txt", text); self.image(f"laneseg_label_w16/{n}.png", mask); self.rows[p.split].append((f"/{n}.{self.ds.image}", f"/laneseg_label_w16/{n}.png", *there))
    def finish(self):
        for s, v in self.rows.items(): self.text(f"list/{s}.txt", "".join(r[0] + "\n" for r in v)); self.text(f"list/{s}_gt.txt", "".join(" ".join(map(str, r)) + "\n" for r in v))
class Llamas(Writer):
    """Every painted dash with its two ends, in pixels and in metres from the camera. l0 and r0 are the lines beside the car."""
    name = "llamas"; needs = ("depth",); pinhole = True
    def picture(self, p):
        q = f"{p.split}/{p.shot.scene['name']}_{p.label}/{p.shot.number:06d}"; self.same(f"color_images/{q}_color_rect.{self.ds.image}", p); lanes = []; sides = dict(l=0, r=0); R, at = self.ds._R[p.index], np.array([p.camera[a] for a in "xyz"])
        for l in sorted(p.lanes("llamas"), key=lambda l: abs(l["offset"])):
            side = "l" if l["offset"] > 0 else "r"; name = f"{side}{sides[side]}"; ms = []
            for k in l["marks"]:
                for a, b in roads.dashes(p.view["marks"][k]):
                    n = max(1, math.ceil(np.linalg.norm(b - a) / 3)); e = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
                    for a_, b_ in zip(e[:-1], e[1:]):
                        s = roads.see(p.camera, np.stack([a_, b_]), p.depth, step=.5)
                        if s is None or len(s["xyz"]) < 2 or s["visible"].mean() < .5: continue
                        x, w = s["uv"][[0, -1]], (s["xyz"][[0, -1]] - at) @ R; k0 = int(x[1, 1] > x[0, 1]); point = lambda v, r=3: dict(zip("xyz", (round(float(u), r) for u in v))); pix = lambda v: dict(x=int(v[0]), y=int(v[1]))
                        ms.append(dict(lane_id=name, pixel_start=pix(x[k0]), pixel_end=pix(x[1 - k0]), world_start=point(w[k0]), world_end=point(w[1 - k0])))
            if ms: lanes.append(dict(lane_id=name, markers=sorted(ms, key=lambda m: -m["pixel_start"]["y"]))); sides[side] += 1
        self.json(f"labels/{q}.json", dict(image_name=q.split("/", 1)[1], projection_matrix=self.ds._K[p.index], lanes=lanes))

class Signs(Writer):
    """GTSDB, GTSRB, TT100K and MTSD: signs with what they say. The back of a sign, or one of a kind the set does not know, is no object there; MTSD has "other-sign" for those."""
    def __init__(self, ds): super().__init__(ds); self.rows = []; self.count = {}; self.d = {}; self.sets = {"train": [], "val": []}
    def signs(self, p, k): return [(t, SIGN_NAMES[t["type"]][k]) for t in p.things if t["cls"] == "traffic sign" and t.get("type") in SIGN_NAMES and SIGN_NAMES[t["type"]][k] is not None]
class GTSDB(Signs):
    name = "gtsdb"
    def picture(self, p):
        self.n = getattr(self, "n", -1) + 1; self.image(f"{self.n:05d}.ppm", p.rgb); self.sets[p.split].append(f"{self.n:05d}.ppm")
        for t, c in self.signs(p, 0): b = _box(t); self.rows.append(f"{self.n:05d}.ppm;{b[0]};{b[1]};{b[2] - 1};{b[3] - 1};{c}")
    def finish(self):
        self.text("gt.txt", "".join(r + "\n" for r in self.rows))
        for s, v in self.sets.items(): self.text(f"{s}.txt", "".join(n + "\n" for n in v))
class GTSRB(Signs):
    name = "gtsrb"
    def picture(self, p):
        for t, c in self.signs(p, 0):
            b = _box(t); w, h = b[2] - b[0], b[3] - b[1]
            if min(w, h) < 15 or t["visibility"] < .5: continue
            m = max(5, round(.1 * max(w, h))); x0, y0, x1, y1 = max(b[0] - m, 0), max(b[1] - m, 0), min(b[2] + m, p.W), min(b[3] + m, p.H); s = "Training" if p.split == "train" else "Test"; k = self.count.get((s, c), 0); self.count[s, c] = k + 1; f = f"{p.shot.scene['index']:05d}_{k:05d}.ppm"; self.image(f"{s}/{c:05d}/{f}", p.rgb[y0:y1, x0:x1]); self.d.setdefault((s, c), []).append((f, x1 - x0, y1 - y0, b[0] - x0, b[1] - y0, b[2] - 1 - x0, b[3] - 1 - y0, c))
    def finish(self):
        for (s, c), rows in self.d.items():
            with open(self.path(s, f"{c:05d}", f"GT-{c:05d}.csv"), "w", newline="") as f: csv.writer(f, delimiter=";").writerows([("Filename", "Width", "Height", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2", "ClassId"), *rows])
class TT100K(Signs):
    name = "tt100k"
    def picture(self, p):
        k = len(self.d) + 1; s = "train" if p.split == "train" else "test"; f = f"{s}/{k}.{self.ds.image}"; self.same(f, p); self.d[str(k)] = dict(path=f, id=k, objects=[dict(category=c, bbox=dict(zip(("xmin", "ymin", "xmax", "ymax"), map(float, t["box"])))) for t, c in self.signs(p, 1)])
    def finish(self): self.json("annotations_all.json", dict(types=sorted({v[1] for v in SIGN_NAMES.values()}), imgs=self.d)); [self.text(f"{s}/ids.txt", "".join(f"{v['id']}\n" for v in self.d.values() if v["path"].startswith(s))) for s in ("train", "test")]
class MTSD(Signs):
    name = "mtsd"
    def picture(self, p):
        self.sets[p.split].append(p.name); self.same(f"images/{p.name}.{self.ds.image}", p); out = []
        for t in p.things:
            if t["cls"] != "traffic sign" or not t.get("type"): continue
            out.append(dict(key=f"{p.name}-{t['id']}", label=SIGN_NAMES[t["type"]][2] if t["type"] in SIGN_NAMES else "other-sign", bbox=dict(zip(("xmin", "ymin", "xmax", "ymax"), map(float, t["box"]))), properties={"barrier": False, "occluded": t["visibility"] < .8, "out-of-frame": _cut(t, p.W, p.H), "exterior": False, "ambiguous": False, "included": False, "direction-or-information": False, "highway": False, "dummy": False}))
        self.json(f"annotations/{p.name}.json", dict(width=p.W, height=p.H, ispano=False, objects=out))
    def finish(self): [self.text(f"splits/{s}.txt", "".join(n + "\n" for n in v)) for s, v in self.sets.items()]

class Bosch(Writer):
    """Bosch Small Traffic Lights. A light that shows its back is left out."""
    name = "bosch_lights"
    def __init__(self, ds): super().__init__(ds); self.rows = {"train": "", "val": ""}
    def picture(self, p):
        f = f"rgb/{p.split}/{p.name}.png"; self.image(f, p.rgb); v = [t for t in p.things if t["cls"] == "traffic light" and t.get("color")]
        self.rows[p.split] += "- boxes:" + ("".join(f"\n  - {{label: {t['color'].capitalize()}, occluded: {str(t['visibility'] < .8).lower()}, x_max: {t['box'][2]}, x_min: {t['box'][0]}, y_max: {t['box'][3]}, y_min: {t['box'][1]}}}" for t in v) or " []") + f"\n  path: ./{f}\n"
    def finish(self): [self.text(f"{'test' if s == 'val' else s}.yaml", v) for s, v in self.rows.items() if v]
class LISA(Writer):
    """LISA traffic lights: a table of boxes for each scene, with go, warning and stop."""
    name = "lisa_lights"; TAG = dict(green="go", yellow="warning", red="stop")
    def __init__(self, ds): super().__init__(ds); self.rows = {}
    def picture(self, p):
        q = f"{p.shot.scene['name']}_{p.label}"; f = f"{q}--{p.shot.number:05d}.{self.ds.image}"; self.same(f"{p.split}/{q}/frames/{f}", p); rows = self.rows.setdefault((p.split, q), [])
        for t in p.things:
            if t["cls"] == "traffic light" and t.get("color"): b = _box(t); rows.append((f"{p.split}/{f}", self.TAG[t["color"]], *b, q, p.shot.number, q, p.shot.number))
    def finish(self):
        for (s, q), rows in self.rows.items():
            with open(self.path("Annotations", s, q, "frameAnnotationsBOX.csv"), "w", newline="") as f: csv.writer(f, delimiter=";").writerows([("Filename", "Annotation tag", "Upper left corner X", "Upper left corner Y", "Lower right corner X", "Lower right corner Y", "Origin file", "Origin frame number", "Origin track", "Origin track frame number"), *rows])

class OpenLaneV2(Writer):
    """Lanes in 3D, how they connect, and which light or sign belongs to which. Both kinds of files: `...json` with centre lines and `...-ls.json` with lane segments. Lights and signs are those of the front camera. The origin is on the road below the rear axle, as in the recordings of the benchmark. Centre lines have 201 points at equal distances, of which its preparation for validation takes every twentieth."""
    name = "openlane"; needs = ("instance",); box = (-50., 50., -25., 25.)
    def __init__(self, ds): super().__init__(ds); self.split = {"train": {}, "val": {}}; self.front = min(range(len(ds.env.camera_list)), key=lambda i: abs(math.remainder(ds.env.camera_list[i]["yaw"], 360)))
    def frame(self, f):
        from .rigs import AXLE; axle = np.array([AXLE, 0., 0.]); m = self.ds.env.map; v = m.around(f.world.ego, box=(self.box[0] + AXLE, self.box[1] + AXLE, *self.box[2:])); v = {n: [{**r, **{q: r[q] - axle for q in ("points", "outline") if q in r}} for r in v[n]] for n in ("lanes", "marks", "crossings")}; seg = f.scene["name"]; stamp = 1_600_000_000_000_000_000 + round(f.time * 1e9); split = f.scene["split"]; self.split[split].setdefault(seg, []).append(f"{stamp}.json"); sensor = {}
        for p in f.pictures: file = f"{split}/{seg}/image/{p.label}/{stamp}.jpg"; self.same(file, p); c = p.camera; sensor[p.label] = dict(image_path=file, extrinsic=dict(rotation=self.ds._R[p.index].tolist(), translation=[c["x"] - AXLE, c["y"], c["z"]]), intrinsic=dict(K=self.ds._K[p.index], distortion=list(c["k"])))
        lanes = [l for l in v["lanes"] if len(l["points"]) > 1]; things = [t for t in f.pictures[self.front].things if t["cls"] in ("traffic light", "traffic sign") and (t.get("color") or t.get("type"))]; many = {}; ids = []
        for l in lanes: n = many[l["id"]] = many.get(l["id"], -1) + 1; ids.append(10_000_000 + l["id"] * 10 + n)                              # a lane that leaves the area and comes back is there twice
        lclc = [[int(b["id"] in a["next"] and np.linalg.norm(a["points"][-1] - b["points"][0]) < 1.) for b in lanes] for a in lanes]; governs = []
        for t in things: k = t["id"]; k = k if k in m.lights else (m._arms or {}).get(k); governs.append(set(m.governs.get(k, ())))
        lcte = [[int(l["id"] in g) for g in governs] for l in lanes]; at = lambda p: np.round(p, 4).tolist()
        elements = [dict(id=t["id"], category=1 if t["cls"] == "traffic light" else 2, attribute=dict(red=1, green=2, yellow=3).get(t.get("color"), 0), points=[t["box"][:2], t["box"][2:]]) for t in things]
        head = dict(version="OpenLane-V2_v2.0", segment_id=seg, meta_data=dict(source="streetloom", source_id=f"{seg} seed {f.scene['seed']}"), timestamp=stamp, sensor=sensor, pose=dict(rotation=f.turn.tolist(), translation=list(map(float, f.place + f.turn @ axle)))); info = f"{split}/{seg}/info/{stamp}"
        self.json(info + ".json", {**head, "annotation": dict(lane_centerline=[dict(id=i, points=at(resample(l["points"], 201))) for i, l in zip(ids, lanes)], traffic_element=elements, topology_lclc=lclc, topology_lcte=lcte)}); kind = {}
        for q in v["marks"]:
            if q["kind"] != "line" or len(q["points"]) < 2: continue
            long = float(np.linalg.norm(np.diff(q["points"], axis=0), axis=1).sum()); mid = q["points"][len(q["points"]) // 2]
            for i, l in enumerate(lanes):
                if l["id"] not in (q["left"], q["right"]): continue
                j = min(int(np.hypot(*(l["points"][:, :2] - mid[:2]).T).argmin()), len(l["points"]) - 2); d = (l["points"][j + 1] - l["points"][j])[:2]; e = mid[:2] - l["points"][j, :2]; off = (d[0] * e[1] - d[1] * e[0]) / max(np.hypot(*d), 1e-6)
                if abs(abs(off) - l["width"] / 2) < 1. and long > kind.get((i, off > 0), (0, 0))[1]: kind[i, off > 0] = 1 if q["style"].startswith(("solid", "double_solid")) else 2, long
        area = [dict(id=i, category=1, points=at(np.concatenate([c["outline"], c["outline"][:1]]))) for i, c in enumerate(v["crossings"])]; none = (0, 0)
        for i, l in enumerate(lanes):                                                                                             # the edge of the road: borders with no lane beyond
            for s, side in ((1, "left"), (-1, "right")):
                if not l[side] and l["junction"] is None: area.append(dict(id=len(area), category=2, points=at(beside(l["points"], s * l["width"] / 2))))
        self.json(info + "-ls.json", {**head, "annotation": dict(lane_segment=[dict(id=n, centerline=at(l["points"]), left_laneline=at(beside(l["points"], l["width"] / 2)), left_laneline_type=kind.get((i, True), none)[0], right_laneline=at(beside(l["points"], -l["width"] / 2)), right_laneline_type=kind.get((i, False), none)[0], is_intersection_or_connector=l["junction"] is not None) for i, (n, l) in enumerate(zip(ids, lanes))], traffic_element=elements, area=area, topology_lsls=lclc, topology_lste=lcte)})
    def scene(self, s):
        seg, m, off = s["name"], self.ds.env.map, None
        if seg not in self.split[s["split"]]: return
        x, y = s["at"][:2] - np.array(self.ds.env.world(s["world"]).origin); v = m.near(float(x), float(y), 200.); self.json(f"{s['split']}/{seg}/sdmap.json", [dict(points=np.round(l["points"][:, :2], 2).tolist(), category="road") for l in v["lanes"]] + [dict(points=np.round(c["points"][:, :2], 2).tolist(), category="cross_walk") for c in v["crossings"]] + [dict(points=np.round(w["points"][:, :2], 2).tolist(), category="side_walk") for w in v["walks"]])
    def finish(self): self.json("data_dict.json", self.split)

class OpenLabel(Writer):
    """ASAM OpenLABEL 1.0, one file for each scene: boxes in the pictures and in space, colours of lights, types of signs, the masks as outlines if OpenCV is there."""
    name = "openlabel"; needs = ("instance", "semantic")
    def __init__(self, ds): super().__init__(ds); self.of = {}
    def frame(self, f):
        from .dataset import _outlines, quaternion
        from .openlabel import Labels, quaternion_of
        n = f.scene["name"]
        if n not in self.of:
            o = self.of[n] = Labels(n, comment=f"{f.scene['scenario'] or 'traffic'}, {f.scene['weather']}, seed {f.scene['seed']}"); o.system("map", "scene_cs"); o.system("ego", "local_cs", "map"); o.context("weather", f.scene["weather"]); o.seconds = []
            for p in f.pictures: c = p.camera; o.system(p.label, "sensor_cs", "ego", (self.ds._R[p.index], [c["x"], c["y"], c["z"]])); o.camera(p.label, p.W, p.H, self.ds._K[p.index], c["k"], c["lens"] or "pinhole")
            for i, l in enumerate(self.ds.env.lidars): k = l.get("label") or f"lidar{i}"; o.system(k, "sensor_cs", "ego", (_axes(l), [l["x"], l["y"], l["z"]])); o.lidar(k)
        o = self.of[n]; i = f.number; o.seconds.append(f.time); R = quaternion(f.turn); o.frame(i, f.time, {**{p.label: f"../{p.file}" for p in f.pictures}, **{(l.get("label") or f"lidar{k}"): f"../{r['file']}" for k, (l, r) in enumerate(zip(self.ds.env.lidars, f.row.get("lidar", [])))}}); o.pose(i, "map", "ego", f.place, [*R[1:], R[0]]); placed = set()
        try: import cv2  # noqa: F401
        except ImportError: cv2 = None
        for p in f.pictures:
            for t, (m, a, b, e) in zip(p.things, p.masks):
                key = f"{t['cls']} {t['id']}"
                if not o.has(key): o.object(key, dict(person="Pedestrian", bicycle="Bicycle").get(t["cls"], "".join(w.capitalize() for w in t["cls"].split())), key=key)
                x0, y0, x1, y1 = t["box"]; data = dict(bbox=[dict(name=f"box {p.label}", stream=p.label, coordinate_system=p.label, val=[round((x0 + x1) / 2, 2), round((y0 + y1) / 2, 2), round(x1 - x0, 2), round(y1 - y0, 2)], attributes=dict(num=[dict(name="visibility", val=t["visibility"])]))])
                edge = _outlines(m[b:e], a, b, p.W, p.H) if cv2 and m[b:e].any() else None
                if edge is not None: data["poly2d"] = [dict(name=f"mask {p.label}", stream=p.label, coordinate_system=p.label, mode="MODE_POLY2D_ABSOLUTE", closed=True, val=np.round(edge.reshape(-1, 2) * [p.W, p.H], 1).reshape(-1).tolist())]
                if key not in placed: placed.add(key); data["cuboid"] = [dict(name="box", coordinate_system="ego", val=[*t["center"], *(round(v, 6) for v in quaternion_of(t["yaw"])), *t["size"]])]; data["num"] = [dict(name="speed", val=t["speed"])]
                if (says := t.get("color") or t.get("type")) and ("text", key) not in placed: placed.add(("text", key)); data["text"] = [dict(name="colour" if "color" in t else "sign", val=says)]
                o.see(i, key, **data)
    def scene(self, s):
        o = self.of.pop(s["name"], None)
        if o is None: return
        for e in s["events"]: o.event(e["event"], min(range(len(o.seconds)), key=lambda k: abs(o.seconds[k] - e["time"])))
        o.save(self.path(s["split"], s["name"] + ".json"))

class _Moved:
    """How everything moved from one frame of a scene to the next: rigid bodies, each with its own motion."""
    def __init__(self, f):
        w = f.world; self.f, self.actors, self.size, self.first = f, w.actors.copy(), w.size, w.env.first_actor; e = w.ego; self.at, self.R = np.array([e.x, e.y, e.z]), f.turn
    def then(self, now, p, ids):
        """Points in the frame of the car at this moment, their object numbers and the next moment: where they are then, in the frame of the car then, which ones moved by themselves, and which ones can be told."""
        from .dataset import turned
        wrap = lambda d: d - np.round(d / self.size) * self.size; step = now.at - self.at; step[:2] = wrap(step[:2]); still = (p @ self.R.T - step) @ now.R; out = still.copy(); good = np.ones(len(p), bool); slot = ids.astype(np.int64) - self.first
        for k in np.unique(slot[(slot > 0) & (slot < len(self.actors))]):
            a, b = self.actors[k], now.actors[k]; me = slot == k; d = b[2:5] - a[2:5]; d[:2] = wrap(d[:2])
            if not a[0] or a[0] != b[0] or a[13] != b[13] or np.hypot(*d[:2]) > 3 + 2 * max(a[8], b[8]) * (now.f.time - self.f.time): good[me] = False; continue
            A, B = turned(*a[5:8]), turned(*b[5:8]); c = a[2:5] - self.at; c[:2] = wrap(c[:2]); out[me] = ((p[me] @ self.R.T - c) @ A @ B.T + c + d - step) @ now.R
        return out, np.linalg.norm(out - still, axis=1) > .05 * (now.f.time - self.f.time) / .1, good
class _Pairs(Writer):
    def __init__(self, ds): super().__init__(ds); self.last = {}
    def scene(self, s): self.last.pop(s["name"], None)
class SceneFlow(_Pairs):
    """Scene flow of the points of the LiDAR, one .npz for each pair of frames: pc1, pc2 (metres in the car's frame: x forward, y left, z up from the road), flow (pc1 + flow is where each point is in the frame of the next sweep, so the car's own way is in it), dynamic, valid, classes, instance, ego (4 x 4, takes standing points of the first sweep to the second)."""
    name = "scene_flow"
    def __init__(self, ds):
        super().__init__(ds)
        if not ds.env.lidars: raise ValueError("scene_flow needs a LiDAR: make(lidar=True)")
    def frame(self, f):
        from .dataset import _host
        many = isinstance(f.obs["lidar"], list); n = len(self.ds.env.lidars); p, t = ([_host((f.obs[q][i] if many else f.obs[q])[f.world.index]) for i in range(n)] for q in ("lidar", "lidar_tag")); ok = [v[:, :3].any(1) for v in p]; now = _Moved(f); now.p = np.concatenate([v[k, :3].astype(float) @ _axes(l).T + [l["x"], l["y"], l["z"]] for v, k, l in zip(p, ok, self.ds.env.lidars)]); now.t = np.concatenate([v[k] for v, k in zip(t, ok)]); was = self.last.get(f.scene["name"]); self.last[f.scene["name"]] = now
        if was is None: return
        q, own, good = was.then(now, was.p, was.t[:, 1]); d = now.at - was.at; d[:2] -= np.round(d[:2] / now.size) * now.size; T = np.eye(4); T[:3, :3] = now.R.T @ was.R; T[:3, 3] = -now.R.T @ d
        np.savez_compressed(self.path(f.scene["split"], f"{f.scene['name']}_f{was.f.number:05d}.npz"), pc1=was.p.astype(np.float32), pc2=now.p.astype(np.float32), flow=(q - was.p).astype(np.float32), dynamic=own & good, valid=good, classes=was.t[:, 0].astype(np.uint8), instance=was.t[:, 1].astype(np.int32), ego=T, seconds=np.float32(f.time - was.f.time))
def png16(a):
    """A picture with 16 bits a channel, grey or RGB, as the bytes of a PNG file."""
    import struct, zlib
    a = a[..., None] if a.ndim == 2 else a; h, w, c = a.shape; part = lambda n, d: struct.pack(">I", len(d)) + n + d + struct.pack(">I", zlib.crc32(n + d)); rows = np.concatenate([np.zeros((h, 1), np.uint8), np.ascontiguousarray(a.astype(">u2")).view(np.uint8).reshape(h, -1)], 1)
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2 if c == 3 else 0, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows.tobytes(), 3)) + part(b"IEND", b"")
class KittiFlow(_Pairs):
    """Optical flow and scene flow as in KITTI 2015: flow forward in time and disparity before and after, each with and without what is hidden in the second picture. There is no right picture; disparities are for one 0.54 m to the right. Everybody moves as a rigid body here, also the legs of people."""
    name = "kitti_flow"; needs = ("depth", "instance", "semantic"); pinhole = True; base = .54
    def __init__(self, ds): super().__init__(ds); self.n = 0; self.rows = {"train": [], "val": []}
    def frame(self, f):
        now = _Moved(f); now.pictures = f.pictures; now.depths = [np.array(p.depth) for p in f.pictures]; was = self.last.get(f.scene["name"]); self.last[f.scene["name"]] = now; f_ = f.scene["split"]
        if was is None: return
        for a, b, d0, d1 in zip(was.pictures, now.pictures, was.depths, now.depths):
            c = a.camera; H, W = a.H, a.W; R = self.ds._R[a.index]; at = np.array([c["x"], c["y"], c["z"]]); (fx, fy), (cx, cy) = c["focal"], c["center"]; v, u = np.mgrid[:H, :W]; ray = np.stack([(u + .5 - cx) / fx, (v + .5 - cy) / fy, np.ones((H, W))], -1); z = np.array(d0, float); far = ~np.isfinite(z) | (z <= 0) | (a.sem == 11)
            z = z if c["kind"] == 0 else z / np.linalg.norm(ray, axis=-1); z[far] = 1.; p = (ray * z[..., None]).reshape(-1, 3) @ R.T + at; q, _, good = was.then(now, p, a.ids.reshape(-1)); q = (q - at) @ R; z1 = q[:, 2]; front = good & (z1 > .1) & ~far.reshape(-1); s = np.where(front, z1, 1.)
            x, y = q[:, 0] / s * fx + cx, q[:, 1] / s * fy + cy; inside = front & (x >= 0) & (x < W) & (y >= 0) & (y < H); i, j = np.clip(y.astype(int), 0, H - 1), np.clip(x.astype(int), 0, W - 1); there = np.array(d1, float)[i, j]; reach = s if c["kind"] == 0 else np.linalg.norm(q, axis=1); seen = inside & (np.abs(there - reach) < np.maximum(.15, .02 * reach)) & ((b.ids[i, j] == a.ids.reshape(-1)) | (np.abs(there - reach) < .05)); n = f"{self.n:06d}"; self.n += 1; self.rows[f_].append(n)
            self.same(f"training/image_2/{n}_10.{self.ds.image}", a); self.same(f"training/image_2/{n}_11.{self.ds.image}", b); du, dv = x - u.reshape(-1) - .5, y - v.reshape(-1) - .5; fits = (np.abs(du) < 511) & (np.abs(dv) < 511)
            for name, ok in (("occ", front & fits), ("noc", seen & fits)):
                flow = np.stack([np.where(ok, du * 64 + 32768, 0), np.where(ok, dv * 64 + 32768, 0), ok], -1).round().reshape(H, W, 3); self.raw(f"training/flow_{name}/{n}_10.png", flow)
                for k, depth, good_ in ((0, z.reshape(-1), ~far.reshape(-1)), (1, s, ok)): self.raw(f"training/disp_{name}_{k}/{n}_10.png", np.where(good_, np.clip(self.base * fx / np.maximum(depth, 1e-3) * 256, 1, 65535), 0).round().reshape(H, W))
            who = np.where(np.isin(a.sem, THINGS), a.ids + 1, 0); u_, inv = np.unique(who, return_inverse=True); self.image(f"training/obj_map/{n}_10.png", np.minimum(inv.reshape(H, W) + (u_[0] != 0), 255).astype(np.uint8)); K = self.ds._K[a.index]; P = lambda t: " ".join(f"{e:.6e}" for r, o in zip(K, (t, 0., 0.)) for e in (*r, o))
            self.text(f"training/calib_cam_to_cam/{n}.txt", f"calib_time: 01-Jan-2026 00:00:00\ncorner_dist: 0.000000e+00\nS_rect_02: {W:.6e} {H:.6e}\nR_rect_00: {' '.join(f'{e:.6e}' for e in np.eye(3).reshape(-1))}\nP_rect_02: {P(0.)}\nP_rect_03: {P(-self.base * fx)}\n")
    def raw(self, name, a):
        path = self.path(name)
        def job(a=a.astype(np.uint16)):
            with open(path, "wb") as f: f.write(png16(a))
        self.ds._jobs.append(self.ds._pool.submit(job))
        while len(self.ds._jobs) > 64: self.ds._jobs.pop(0).result()
    def finish(self): [self.text(f"{s}.txt", "".join(n + "\n" for n in v)) for s, v in self.rows.items()]

WRITERS = {w.name: w for w in (VOC, Cityscapes, Panoptic, BDD, Vistas, MOT, KittiTracking, KittiRoad, TuSimple, CULane, Llamas, GTSDB, GTSRB, TT100K, MTSD, Bosch, LISA, OpenLaneV2, OpenLabel, SceneFlow, KittiFlow)}

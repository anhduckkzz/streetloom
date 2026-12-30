"""ASAM OpenLABEL 1.0, written and read.

    o = Labels("scene", comment="..."); o.object("car 7", "Car", key="7"); o.see(0, "7", bbox=[...]); o.save("scene.json")
    o = streetloom.openlabel.read("scene.json"); o.boxes(frame=0, system="CAM_FRONT")      # also files of others: everything with a bbox or cuboid"""
import json, math
import numpy as np

def quaternion_of(yaw, slope=0., bank=0.):
    """x, y, z, w of something that stands like this (slope: nose up)."""
    from .dataset import quaternion, turned
    w, x, y, z = quaternion(turned(yaw, slope, bank)); return [x, y, z, w]
def _spans(frames):
    out = []
    for f in sorted(set(int(f) for f in frames)):
        if out and out[-1]["frame_end"] == f - 1: out[-1]["frame_end"] = f
        else: out.append(dict(frame_start=f, frame_end=f))
    return out
class Labels:
    def __init__(self, name, comment="", annotator="Streetloom", data=None):
        self.d = data or dict(metadata=dict(schema_version="1.0.0", name=name, annotator=annotator, comment=comment), coordinate_systems={}, objects={}, frames={}); self._ids = {}; self._frames = {}; self._pointers = {}
    def _part(self, n): return self.d.setdefault(n, {})
    def system(self, name, type, parent="", pose=None):
        """A coordinate system: scene_cs, local_cs, sensor_cs or custom_cs. `pose`: rotation matrix and place in its parent."""
        s = self._part("coordinate_systems"); s[name] = dict(type=type, parent=parent, children=[])
        if parent: s[parent]["children"].append(name)
        if pose is not None: R, t = pose; s[name]["pose_wrt_parent"] = dict(matrix4x4=[*(float(v) for r, q in zip(np.asarray(R, float), t) for v in (*r, q)), 0., 0., 0., 1.])
    def camera(self, name, width, height, K, distortion=(), description=""):
        self._part("streams")[name] = dict(type="camera", description=description, stream_properties=dict(intrinsics_pinhole=dict(camera_matrix_3x4=[float(v) for r in K for v in (*r, 0.)], distortion_coeffs_1xN=[float(v) for v in distortion], width_px=int(width), height_px=int(height))))
    def lidar(self, name, description=""): self._part("streams")[name] = dict(type="lidar", description=description)
    def object(self, name, type, key=None, data=None, system=None):
        k = str(len(self._ids)); self._ids[key or name] = k; self._part("objects")[k] = dict(name=name, type=type, **({"object_data": data} if data else {}), **({"coordinate_system": system} if system else {})); return k
    def has(self, key): return key in self._ids
    def frame(self, i, time=None, files=None):
        f = self._part("frames").setdefault(str(i), {}); p = f.setdefault("frame_properties", {})
        if time is not None: p["timestamp"] = f"{time:.6f}"
        for n, file in (files or {}).items(): p.setdefault("streams", {})[n] = dict(uri=file)
        return f
    def pose(self, i, src, dst, at, quaternion): self.frame(i)["frame_properties"].setdefault("transforms", {})[f"{dst}_to_{src}"] = dict(src=dst, dst=src, transform_src_to_dst=dict(quaternion=[float(v) for v in quaternion], translation=[float(v) for v in at]))
    def see(self, i, key, **data):
        """What is known about an object in one frame: lists of bbox, cuboid, poly2d, num, text, vec ..."""
        k = self._ids[key]; o = self.frame(i).setdefault("objects", {}).setdefault(k, dict(object_data={}))["object_data"]
        for n, v in data.items(): o.setdefault(n, []).extend(v); [self._pointers.setdefault(k, {}).setdefault((q["name"], n), set()).add(i) for q in v]
        self._frames.setdefault(("objects", k), set()).add(i)
    def _span(self, part, name, type, frames, **more):
        k = str(len(self._part(part))); self.d[part][k] = dict(name=name, type=type, **more, **({"frame_intervals": _spans(frames)} if frames is not None else {}))
        for f in frames or (): self.frame(f).setdefault(part, {})[k] = {} if part != "relations" else dict(self.d[part][k], frame_intervals=[dict(frame_start=f, frame_end=f)])
        return k
    def context(self, name, value): self._part("contexts")[str(len(self._part("contexts")))] = dict(name=name, type=name.capitalize(), context_data=dict(text=[dict(name="value", val=str(value))]))
    def act(self, what, key, frames): a = self._span("actions", f"{what} {self._ids[key]}", what, None, frame_intervals=_spans(frames)); self.relate("isSubjectOfAction", key, ("action", a), None)
    def event(self, what, frame, key=None):
        a = self._span("events", what, what, [frame])
        if key: self.relate("isSubjectOfEvent", key, ("event", a), None)
    def relate(self, what, subject, object, frames):
        k = str(len(self._part("relations"))); o = object if isinstance(object, tuple) else ("object", self._ids[object]); self.d["relations"][k] = dict(name=what, type=what, rdf_subjects=[dict(type="object", uid=self._ids[subject])], rdf_objects=[dict(type=o[0], uid=o[1])], **({"frame_intervals": _spans(frames)} if frames is not None else {}))
    def done(self):
        for (part, k), f in self._frames.items(): self.d[part][k]["frame_intervals"] = _spans(f)
        for k, v in self._pointers.items(): self.d["objects"][k]["object_data_pointers"] = {n: dict(type=kind, frame_intervals=_spans(f)) for (n, kind), f in v.items()}
        if self.d.get("frames"): self.d["frame_intervals"] = _spans(self.d["frames"])
        return dict(openlabel=self.d)
    def save(self, path):
        with open(path, "w", encoding="utf8") as f: json.dump(self.done(), f, default=lambda o: o.item())
        return path
    # ---- reading
    @property
    def frames(self): return sorted(map(int, self.d.get("frames", {})))
    def boxes(self, frame, system=None):
        """Boxes in a frame: dicts with `id`, `name`, `cls` and `box` (left, top, right, bottom) or `center`, `size`, `quaternion` (x, y, z, w) and `yaw`."""
        out = []; every = self.d.get("objects", {})
        for k, o in self.d.get("frames", {}).get(str(frame), {}).get("objects", {}).items():
            q = {**every.get(k, {}), **{a: b for a, b in o.items() if a != "object_data"}}
            for b in o.get("object_data", {}).get("bbox", []):
                s = b.get("coordinate_system", q.get("coordinate_system"))
                if system in (None, s): x, y, w, h = b["val"]; out.append(dict(id=k, name=q.get("name"), cls=q.get("type"), system=s, box=[x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
            for b in o.get("object_data", {}).get("cuboid", []):
                s = b.get("coordinate_system", q.get("coordinate_system")); v = b["val"]
                if system not in (None, s): continue
                if len(v) == 10: x, y, z, w = v[3:7]; yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); turn = [x, y, z, w]
                else: yaw = v[5]; turn = quaternion_of(v[5], -v[4], v[3])
                out.append(dict(id=k, name=q.get("name"), cls=q.get("type"), system=s, center=v[:3], quaternion=turn, yaw=yaw, size=v[-3:]))
        return out
def read(path):
    with open(path, encoding="utf8") as f: d = json.load(f)
    if "openlabel" not in d: raise ValueError(f"{path} is no OpenLABEL file")
    return Labels("", data=d["openlabel"])

"""The map as data, like the maps that self-driving cars carry.

    env.map                                  # all of it: lanes and how they connect, markings, crossings, lights, signs
    env.map.save("city.osm")                 # Lanelet2; "city.xodr" is OpenDRIVE, "city.geojson" GeoJSON, "city.json" everything
    v = env.map.around(env.world(0).ego, 60) # what lies within 60 m of a car, in its frame: forward, left, up

A lane is a dict: `id`, `junction` (its number, or None outside), `turn` ("none", "straight", "left", "right"), `width`, `speed_limit` in m/s, `stop` (metres along it where drivers wait, or None), `rule` ("free", "yield",
"stop", "light"), `next` and `prev` (lanes it leads to and comes from), `left` and `right` (None, or a dict with `lane`, `same_direction` and `change`: whether one may move over), `crossings`, `points` (n, 3).
A mark is what is painted: `kind` ("line", "crosswalk", "stop_line", "arrow"), `style`, `color`, `width`, `dash`, for lines `left` and `right` (the lanes beside it), and `points`: the middle of a line, the outline of all else.
`style` of a line, seen along it, from left to right: "solid", "dashed", "double_solid", "double_dashed", "solid_dashed", "dashed_solid", "dots"; of an arrow "left", "straight", "straight_left"."""
import json, math
import numpy as np

STYLES = ("solid", "dashed", "double_solid", "double_dashed", "solid_dashed", "dashed_solid", "dots")
MARKS = ("line", "crosswalk", "stop_line", "arrow")
SIGNS = {"stop": "stop", "yield": "yield", "limit30": "speed_limit_30", "limit40": "speed_limit_40", "limit50": "speed_limit_50", "noentry": "no_entry", "oneway": "one_way", "noparking": "no_parking", "parking": "parking", "crossing": "pedestrian_crossing"}

def frame(yaw, slope=0., bank=0.):
    from .dataset import turned
    return turned(yaw, slope, bank)
def heading(p):
    """Heading at every point of a line."""
    d = np.gradient(np.asarray(p, float)[:, :2], axis=0); return np.arctan2(d[:, 1], d[:, 0])
def beside(p, left):
    """The line `left` metres to the left of `p`."""
    p = np.asarray(p, float); a = heading(p); q = p.copy(); q[:, 0] -= np.sin(a) * left; q[:, 1] += np.cos(a) * left; return q
def length(p): return float(np.linalg.norm(np.diff(np.asarray(p, float)[:, :3], axis=0), axis=1).sum())
def resample(p, n):
    """`n` points at equal distances along a line."""
    p = np.asarray(p, float); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]); t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, p[:, k]) for k in range(p.shape[1])], 1)
def cut(p, inside):
    """The stretches of a line whose points are `inside`."""
    k = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(int))); return [p[a:b] for a, b in zip(k[::2], k[1::2]) if b - a > 1]

class Map:
    def __init__(self, data):
        d = json.loads(data) if isinstance(data, (str, bytes)) else data; self.raw = d; self.size, self.repeats, self.origin = d["size"], d["repeats"], tuple(d["origin"]); self.place, self.credit = d.get("place"), d.get("credit")      # latitude and longitude of the point (0, 0) of the file, and whom the data belongs to
        full = lambda rows: [dict(r, points=np.array(r["points"], float).reshape(-1, 3)) for r in rows]
        self.lanes = {l["id"]: l for l in full(d["lanes"])}; self.marks, self.crossings, self.walks = full(d["marks"]), full(d["crossings"]), full(d["walks"]); self.junctions = {j["id"]: j for j in d["junctions"]}
        self.lights = {l["id"]: l for l in d["lights"]}; self.signs = {s["id"]: dict(s, type=s["type"] if s["type"] in SIGNS.values() else SIGNS.get(s["type"], "other")) for s in d["signs"]}; self._governs = self._arms = None
        rows, self.crossings, new = self.crossings, [], {}; mid = np.array([c["points"].mean(0) for c in rows]).reshape(-1, 3)
        for i, c in enumerate(rows):                                                             # people walk over in two tracks, a metre apart; it is one crossing
            if c["id"] in new: continue
            j = next((j for j in np.flatnonzero(np.linalg.norm(mid - mid[i], axis=1) < 1.6) if j > i and rows[j]["id"] not in new and set(rows[j]["lanes"]) & set(c["lanes"])), None); p = c["points"]; n = new[c["id"]] = len(self.crossings)
            if j is not None: q = rows[j]["points"]; new[rows[j]["id"]] = n; q = q[::-1] if np.linalg.norm(q[0] - p[0]) > np.linalg.norm(q[-1] - p[0]) else q; p = (p + q) / 2
            self.crossings.append(dict(c, id=n, points=p, outline=self._outline(p), lanes=sorted(set(c["lanes"]) | (set(rows[j]["lanes"]) if j is not None else set()))))
        for l in self.lanes.values(): l["crossings"] = sorted({new[k] for k in l["crossings"] if k in new})
        self._centres = {n: np.array([p["points"][:, :2].mean(0) for p in v]).reshape(-1, 2) for n, v in dict(lanes=self.lanes.values(), marks=self.marks, crossings=self.crossings, walks=self.walks).items()}
        self._reach = {n: np.array([np.linalg.norm(p["points"][:, :2] - c, axis=1).max() for p, c in zip(v, self._centres[n])]) for n, v in dict(lanes=self.lanes.values(), marks=self.marks, crossings=self.crossings, walks=self.walks).items()}
    def __repr__(self): return f"<Map: {len(self.lanes)} lanes, {len(self.marks)} marks, {len(self.crossings)} crossings, {len(self.lights)} lights, {len(self.signs)} signs>"
    @staticmethod
    def _outline(p, half=1.5):
        a, b = p[0], p[-1]; d = b[:2] - a[:2]; n = np.array([-d[1], d[0], 0.]) / max(float(np.hypot(*d)), 1e-6) * half; return np.array([a + n, b + n, b - n, a - n])
    @property
    def governs(self):
        """For every light the lanes it is for: the ways through the junction."""
        if self._governs is None:
            ways = {}
            for l in self.lanes.values():
                if l["phase"] is not None: ways.setdefault((l["junction"], l["phase"]), []).append((l["id"], float(heading(l["points"])[0])))
            self._governs = {k: [i for i, a in ways.get((v["junction"], v["phase"]), []) if math.cos(a - v["yaw"]) > .6] for k, v in self.lights.items()}
        return self._governs
    def lights_of(self, lane):
        """Numbers of the lights that a lane must obey, as in the boxes: on the post, and on the arm over the road."""
        lane = self.lanes[lane]; ways = {lane["id"]} | {n for n in lane["next"] if self.lanes[n]["phase"] is not None}; return [n for k, v in self.governs.items() if ways & set(v) for n in (k, self.lights[k]["arm"])]
    def color(self, light, time):
        """green, yellow or red: what a light (its number, on the post or on the arm) shows at `env.world(i).time`."""
        if self._arms is None: self._arms = {v["arm"]: k for k, v in self.lights.items()}
        l = self.lights.get(light) or self.lights[self._arms[light]]; j = self.junctions[l["junction"]]; n = j["phases"]; t = (time + j["offset"] + (n - l["phase"]) * 18.) % (n * 18.); return "green" if t < 13 else "yellow" if t < 16 else "red"
    def shows(self, number, look, time=0.):
        """What a camera that looks along `look` (its heading on the map) reads on a light or sign: the colour, the type of the sign, or None when it only sees the back."""
        if number in self.signs: s = self.signs[number]; return s["type"] if math.sin(s["yaw"] - look) < -.05 else None
        if self._arms is None: self._arms = {v["arm"]: k for k, v in self.lights.items()}
        l = self.lights.get(number) or self.lights.get(self._arms.get(number)); return self.color(number, time) if l and math.cos(l["yaw"] - look) > .05 else None
    def edges(self, lane):
        """Left and right border of a lane."""
        l = self.lanes[lane]; return beside(l["points"], l["width"] / 2), beside(l["points"], -l["width"] / 2)
    def _place(self, car):
        g = lambda n, d=0.: float(car.get(n, d) if isinstance(car, dict) else getattr(car, n, d)); return np.array([g("x"), g("y"), g("z")]), frame(g("yaw"), g("slope"), g("bank"))
    def _wrap(self, d): return d - np.round(d / self.size) * self.size if self.repeats else d
    def near(self, x, y, radius=100.):
        """What lies within `radius` metres of a place, uncut and in metres of the map file, as rows of `lanes`, `marks`, `crossings`, `walks`, `lights` and `signs`. Where the city repeats, everything is moved next to the place."""
        off = np.array([*self.origin, 0.]); at = np.array([x, y], float) + off[:2]; out = {}
        def moved(c): return np.round((c - at) / self.size) * self.size if self.repeats else np.zeros_like(c)
        for name, rows in (("lanes", list(self.lanes.values())), ("marks", self.marks), ("crossings", self.crossings), ("walks", self.walks)):
            c = self._centres[name]; new = out[name] = []; shift = moved(c)
            for i in np.flatnonzero(np.linalg.norm(c - shift - at, axis=1) - self._reach[name] < radius + 15) if len(c) else ():
                d = np.array([*shift[i], 0.]) + off; p = rows[i]["points"] - d
                if np.linalg.norm(p[:, :2] - (x, y), axis=1).min() < radius + (15 if name == "marks" else 0): new.append({**rows[i], "points": p, **({"outline": rows[i]["outline"] - d} if name == "crossings" else {})})
        for name in ("lights", "signs"):
            out[name] = []
            for r in getattr(self, name).values():
                p = np.array(r["point"], float); p = p - np.array([*moved(p[:2]), 0.]) - off
                if np.hypot(p[0] - x, p[1] - y) < radius: out[name].append({**r, "point": p})
        return out
    def around(self, car, radius=60., box=None):
        """What lies within `radius` metres of a car (anything with x, y, z and yaw), in its frame: `lanes`, `marks`, `crossings`, `walks`, `lights`, `signs`. Lines are cut where they leave the circle, and a line that comes back is there
        twice. `box`: instead of the circle (metres to the back, front, right, left), such as (-30, 30, -15, 15)."""
        at, R = self._place(car); far = radius if box is None else math.hypot(max(abs(box[0]), abs(box[1])), max(abs(box[2]), abs(box[3]))); out = {}
        ok = (lambda q: np.hypot(q[:, 0], q[:, 1]) <= radius) if box is None else (lambda q: (q[:, 0] >= box[0]) & (q[:, 0] <= box[1]) & (q[:, 1] >= box[2]) & (q[:, 1] <= box[3]))
        def local(p, c): d = p - at; d[:, :2] += self._wrap(c - at[:2]) - (c - at[:2]); return d @ R
        for name, rows in (("lanes", list(self.lanes.values())), ("marks", self.marks), ("crossings", self.crossings), ("walks", self.walks)):
            c = self._centres[name]; new = out[name] = []
            if not len(rows): continue
            d = self._wrap(c - at[:2])
            for i in np.flatnonzero(np.hypot(d[:, 0], d[:, 1]) - self._reach[name] <= far):
                r = rows[i]; closed = name == "crossings" or name == "marks" and r["kind"] != "line"
                if closed:
                    p = local(r["points"].copy(), c[i])
                    if ok(p).any(): new.append({**r, "points": p, **({"outline": local(r["outline"].copy(), c[i])} if name == "crossings" else {})})
                    continue
                p = r["points"]; has = "s" in r; p = self._dense(np.column_stack([p, r["s"]]) if has else p); t = p[:, 3] if has else None; p = local(p[:, :3].copy(), c[i]); on = ok(p)
                for q in cut(np.arange(len(p)), on): new.append({**r, "points": p[q], "whole": len(q) == len(p), **({"s": t[q]} if has else {})})
        for name, rows in (("lights", self.lights), ("signs", self.signs)):
            out[name] = []
            for r in rows.values():
                p = np.array(r["point"], float); p = local(p[None], p[:2])
                if ok(p)[0]: out[name].append({**r, **({"governs": self.governs[r["id"]]} if name == "lights" else {}), "point": p[0], "yaw": math.remainder(r["yaw"] - math.atan2(R[1, 0], R[0, 0]), 2 * math.pi)})
        return out
    @staticmethod
    def _dense(p, most=1.):
        n = max(2, math.ceil(length(p) / most) + 1); return p.copy() if len(p) >= n else resample(p, n)
    def save(self, path, **k):
        """By the ending: .osm Lanelet2, .xodr OpenDRIVE, .geojson, .json with everything."""
        end = str(path).lower().rsplit(".", 1)[-1]
        if end == "json":
            with open(path, "w", encoding="utf8") as f: json.dump(self.raw, f)
            return path
        from . import standards
        if end not in ("osm", "xodr", "geojson"): raise ValueError("the ending is .osm (Lanelet2), .xodr (OpenDRIVE), .geojson or .json")
        return dict(osm=standards.write_lanelet2, xodr=standards.write_opendrive, geojson=standards.write_geojson)[end](self, path, **k)
    @staticmethod
    def load(path):
        """A map saved as .json."""
        with open(path, encoding="utf8") as f: return Map(f.read())

def topology(view):
    """Of what `around` gave: which lane leads to which, `lanes` x `lanes`, and which must obey which light, `lanes` x `lights`, as matrices of 0 and 1."""
    lanes, lights = view["lanes"], view["lights"]; a = np.zeros((len(lanes), len(lanes)), np.uint8); b = np.zeros((len(lanes), len(lights)), np.uint8)
    for i, l in enumerate(lanes):
        for j, m in enumerate(lanes):
            if m["id"] in l["next"] and np.linalg.norm(l["points"][-1, :2] - m["points"][0, :2]) < 2.5: a[i, j] = 1
        for j, t in enumerate(lights): b[i, j] = l["id"] in t["governs"] or any(n in t["governs"] for n in l["next"])
    return a, b

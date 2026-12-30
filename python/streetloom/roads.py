"""The road in a picture: which marking every pixel belongs to, which lane, where one may drive, and the lines a lane detector looks for.

    v = env.map.around(env.world(0).ego, 80); c = env.camera_list[0]; depth, classes = obs["depth"][0, 0], obs["semantic"][0, 0]
    mark = roads.mark_image(c, depth, classes, v)      # number in v["marks"] for every painted pixel, -1 elsewhere
    area = roads.drivable(c, depth, classes, v)        # 1 the own lane, 2 lanes one can change to
    lines = roads.lane_lines(c, v, depth)              # every line as points in the picture and in space, and which of them can be seen
"""
import math
import numpy as np
from .cameras import _out, axes, project
from .hdmap import MARKS, beside, cut, heading, length, resample

ROAD, PAINT = 1, 24                      # in `semantic`
CELL = .1                                # metres, of the plan the pixels are looked up in
_PLANS = {}
def _host(a): return a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)

def rays(c):
    """For every pixel of a camera where it looks, in the car's frame: `rays(c) * depth[..., None]` plus the place of the camera is the point it shows."""
    key = (c["width"], c["height"], c["kind"], c["focal"], c["center"], tuple(c["k"]), c["cut"], c["yaw"], c["pitch"], c["roll"])
    if key not in _PLANS:
        y, x = np.mgrid[:c["height"], :c["width"]] + .5; u, v = (x - c["center"][0]) / c["focal"][0], (y - c["center"][1]) / c["focal"][1]
        if c["kind"]:                      # with these lenses depth is the distance from the camera, else it counts along the axis
            r = np.hypot(u, v); a = np.linspace(0, np.radians(c["cut"]) / 2, 20001); t = np.interp(r, _out(c["kind"], c["k"], a), a, right=np.nan); s = np.where(r > 1e-9, 1 / np.maximum(r, 1e-9), 0.); d = np.stack([u * s * np.sin(t), v * s * np.sin(t), np.cos(t)], -1)
        else: d = np.stack([u, v, np.ones_like(u)], -1)
        while len(_PLANS) > 15: _PLANS.pop(next(iter(_PLANS)))
        _PLANS[key] = (d @ axes(c)).astype(np.float32)
    return _PLANS[key]
def points(c, depth):
    """The point every pixel shows: forward, left and up from the car, in metres. Not a number in the sky."""
    d = _host(depth)[..., None]; return np.where(d > 0, rays(c) * d + np.array([c["x"], c["y"], c["z"]], np.float32), np.nan)

class _Plan:
    """A picture of the ground from above that holds a number and a height for every place."""
    def __init__(self, far):
        from PIL import Image, ImageDraw
        n = int(2 * far / CELL) + 1; self.far, self.n = far, n; self.a, self.z = Image.new("I", (n, n), -1), Image.new("F", (n, n)); self.draw = ImageDraw.Draw(self.a), ImageDraw.Draw(self.z)
    def _at(self, p): return [((x + self.far) / CELL, (y + self.far) / CELL) for x, y in np.asarray(p)[:, :2]]
    def area(self, p, k): q = self._at(p); self.draw[0].polygon(q, fill=k); self.draw[1].polygon(q, fill=float(np.mean(np.asarray(p)[:, 2])))
    def line(self, p, wide, k):
        a, b = beside(p, wide / 2), beside(p, -wide / 2)
        for i in range(len(p) - 1): self.area([a[i], a[i + 1], b[i + 1], b[i]], k)
    def look(self, p, high=.6):
        """The number at each point (n, 3), -1 where there is none at its height."""
        a, z = np.array(self.a), np.array(self.z); i = np.nan_to_num((p[:, :2] + self.far) / CELL, nan=-1).astype(int); ok = (i >= 0).all(1) & (i < self.n).all(1); out = np.full(len(p), -1, np.int32); x, y = i[ok].T; v = a[y, x]; v[abs(z[y, x] - p[ok, 2]) > high] = -1; out[ok] = v; return out
def _far(view): return max([1.] + [float(abs(r["points"][:, :2]).max()) for n in ("lanes", "marks") for r in view[n]]) + 2.
def _spread(m): return m["width"] * (1 if m["style"] in ("solid", "dashed", "dots") else 3.7)
def _pick(c, depth, classes, wanted, plan):
    on = np.isin(_host(classes), wanted); out = np.full(on.shape, -1, np.int32); out[on] = plan.look(points(c, depth)[on]); return out

def mark_image(c, depth, classes, view):
    """For every painted pixel the number of its marking in `view["marks"]`, -1 for all others."""
    p = _Plan(_far(view))
    for kind in ("line", "crosswalk", "stop_line", "arrow"):
        for k, m in enumerate(view["marks"]):
            if m["kind"] != kind: continue
            if kind == "line": p.line(m["points"], _spread(m) + .5, k)
            else: mid = m["points"].mean(0); d = m["points"] - mid; p.area(mid + d * (1 + .15 / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), .1)), k)
    return _pick(c, depth, classes, [PAINT], p)
def _lanes_plan(view):
    p = _Plan(_far(view))
    for ways in (True, False):
        for k, l in enumerate(view["lanes"]):
            if (l["junction"] is not None) == ways: p.line(l["points"], l["width"], k)
    return p
def lane_image(c, depth, classes, view):
    """For every pixel of the road the number of its lane in `view["lanes"]`, -1 elsewhere. Where ways cross in a junction one of them is given."""
    return _pick(c, depth, classes, [ROAD, PAINT], _lanes_plan(view))

def own_lane(view):
    """Number in `view["lanes"]` of the lane the car is in, None if it is in none. In a junction: the way whose direction fits best."""
    best = None
    for k, l in enumerate(view["lanes"]):
        p = l["points"]; d = np.hypot(p[:, 0], p[:, 1]); i = int(d.argmin()); a = heading(p)[i]; side = abs(-p[i, 0] * -math.sin(a) + -p[i, 1] * math.cos(a)); along = abs(-p[i, 0] * math.cos(a) + -p[i, 1] * math.sin(a))
        if along > 1.5 or side > l["width"] / 2 + .3 or math.cos(a) < .3 or abs(p[i, 2]) > 2: continue
        cost = side + 2 * abs(math.sin(a))
        if best is None or cost < best[0]: best = cost, k
    return None if best is None else best[1]
def reachable(view, own=None):
    """What the car may use: numbers of its own lane and where that leads, and of the lanes it could change to and where those lead."""
    own = own_lane(view) if own is None else own; by = {}; direct, other = set(), set()
    if own is None: return direct, other
    for k, l in enumerate(view["lanes"]): by.setdefault(l["id"], []).append(k)
    def follow(start, into, but=()):
        todo = [start]
        while todo:
            k = todo.pop()
            if k in into or k in but: continue
            into.add(k); end = view["lanes"][k]["points"][-1]
            for n in view["lanes"][k]["next"]: todo += [j for j in by.get(n, ()) if np.linalg.norm(view["lanes"][j]["points"][0, :2] - end[:2]) < 2.5]
    follow(own, direct); todo = [own]; seen = set()
    while todo:
        k = todo.pop()
        if k in seen: continue
        seen.add(k)
        for s in ("left", "right"):
            n = view["lanes"][k][s]
            if n and n["same_direction"] and n["change"]:
                for j in by.get(n["lane"], ()): follow(j, other, direct); todo.append(j)
    return direct, other
def drivable(c, depth, classes, view):
    """0 not for the car, 1 its own lane and where it leads, 2 lanes it could change to, as a picture of 8 bit."""
    direct, other = reachable(view); lane = lane_image(c, depth, classes, view); out = np.zeros(lane.shape, np.uint8); out[np.isin(lane, sorted(other))] = 2; out[np.isin(lane, sorted(direct))] = 1; return out

def dashes(m):
    """The painted pieces of a dashed line: start and end of each, (n, 2, 3). A line without gaps is one piece."""
    p = m["points"]
    if "s" not in m or not m["dash"][1] or m["style"] not in ("dashed", "double_dashed", "dots", "solid_dashed", "dashed_solid"): return np.stack([p[:1], p[-1:]], 1)
    s = np.asarray(m["s"], float); d, g = m["dash"]; k = np.arange(math.floor((s[0] - g / 2) / (d + g)), math.ceil((s[-1] - g / 2) / (d + g)) + 1); a = g / 2 + k * (d + g); ab = np.stack([np.maximum(a, s[0]), np.minimum(a + d, s[-1])], 1); ab = ab[ab[:, 1] - ab[:, 0] > .05]
    return np.stack([np.interp(ab, s, p[:, i]) for i in range(3)], -1)

def see(c, p, depth=None, step=.5, near=.35):
    """A line of the car's frame in the picture of a camera: `xyz`, `uv` and `visible` for a point every `step` metres. None if less than two points lie in it."""
    p = resample(p, max(2, math.ceil(length(p) / step) * 5 + 1)); uv, ok = project(c, p); i = np.flatnonzero(ok)       # finely, so that a line ends where the picture does
    if len(i) < 2: return None
    i = i[(i % 5 == 0) | (i == i[0]) | (i == i[-1])]; p, uv = p[i], uv[i]; seen = np.ones(len(p), bool)
    if depth is not None:
        d = _host(depth); i = np.clip(uv.astype(int), 0, [c["width"] - 1, c["height"] - 1]); z = d[i[:, 1], i[:, 0]]; there = np.linalg.norm(rays(c)[i[:, 1], i[:, 0]] * z[:, None], axis=1); far = np.linalg.norm(p - [c["x"], c["y"], c["z"]], axis=1); seen = (z == 0) | (there > far * .97 - near)
    return dict(xyz=p, uv=uv, visible=seen)
def lane_lines(c, view, depth=None, step=.5, curbs=True, near=.35, line="middle"):
    """The lines along lanes, as a lane detector should find them: painted ones, and with `curbs` the edges of the road that have no paint. A list of dicts: `style` ("curb" for an edge), `color`, `side` ("left" or "right" of the
    car), `left` and `right` (the lanes beside it), `mark` (its number in `view["marks"]`, None for an edge), `offset` (metres to the left where it is nearest), `at` (metres ahead of that place), `along` (1: it runs as the car drives,
    0: across), `xyz` (n, 3) in the car's frame, `uv` (n, 2) in pixels, and `visible` (n): nothing hides that point. Points outside the picture are left out. Annotators draw a dashed line through its gaps, and so does this.
    `depth`: without it everything counts as visible. `near`: how much closer than the line the pixel may be. `line`: what of the paint is meant, its "middle", the "inner" edge towards the car or the "outer" one; data sets differ."""
    if line not in ("middle", "inner", "outer"): raise ValueError("line is 'middle', 'inner' or 'outer'")
    rows = [dict(style=m["style"], color=m["color"], mark=k, left=m["left"], right=m["right"], p=m["points"]) for k, m in enumerate(view["marks"]) if m["kind"] == "line"]; out = []
    if curbs:
        painted = np.concatenate([resample(r["p"], max(2, int(length(r["p"])) + 1)) for r in rows] or [np.full((1, 3), 1e9)])
        for l in view["lanes"]:
            if l["junction"] is not None: continue
            for side in ("left", "right"):
                if l[side] is not None: continue
                p = beside(l["points"], l["width"] / 2 * (1 if side == "left" else -1)); free = np.array([np.hypot(*(painted[:, :2] - q[:2]).T).min() > .8 for q in p])
                for q in cut(p, free): out.append(dict(style="curb", color="none", mark=None, left=None if side == "left" else l["id"], right=l["id"] if side == "left" else None, p=q))
    done = []
    for r in rows + out:
        p = r.pop("p"); k = int(np.hypot(p[:, 0], p[:, 1]).argmin()); a = heading(p)[k]; left = p[k, 1] * math.cos(a) - p[k, 0] * math.sin(a); left = left if math.cos(a) >= 0 else -left
        if line != "middle" and r["mark"] is not None: half = _spread(view["marks"][r["mark"]]) / 2 * (1 if (left > 0) == (line == "outer") else -1); p = beside(p, half if math.cos(a) >= 0 else -half)
        q = see(c, p, depth, step, near)
        if q: done.append(dict(r, side="left" if left > 0 else "right", offset=float(left), at=float(p[k, 0]), along=abs(math.cos(a)), **q))
    return done
def detect(c, view, depth=None, line="middle", hidden=True, curbs=False, ahead=25.):
    """What data sets for lane detection label: the lines along the road the car is on, pieces of one line joined, from left to right. Each is a dict like those of `lane_lines`, with `marks` (its numbers in `view["marks"]`).
    `hidden`: also draw a line where a car covers it, as TuSimple and CULane do; a line of which nothing can be seen is left out either way. `ahead`: a line that only begins farther away does not count."""
    v = [l for l in lane_lines(c, view, depth, curbs=curbs, line=line) if l["along"] > .7]; v = [dict(l, marks=[] if l["mark"] is None else [l["mark"]]) for l in v]
    for l in v:
        if np.hypot(*l["xyz"][0, :2]) > np.hypot(*l["xyz"][-1, :2]): l.update({n: l[n][::-1] for n in ("xyz", "uv", "visible")})
    v.sort(key=lambda l: float(np.hypot(*l["xyz"][0, :2]))); out = []
    for l in v:
        for q in out:
            a, b = q["xyz"][-2:]; d = l["xyz"][0] - b; t = (b - a)[:2] / max(np.hypot(*(b - a)[:2]), 1e-9); ahead_, side = float(d[:2] @ t), abs(float(d[0] * t[1] - d[1] * t[0]))
            if -1. < ahead_ < 3.5 and side < .4 and len(l["xyz"]) > 1 and l["style"] == q["style"]: q.update({n: np.concatenate([q[n], l[n]]) for n in ("xyz", "uv", "visible")}, marks=q["marks"] + l["marks"]); break
        else: out.append(l)
    keep = []
    for l in out:
        if not l["visible"].any() or np.hypot(*l["xyz"][0, :2]) > ahead or l["xyz"][-1, 0] < 0 and c["yaw"] % 360 == 0: continue
        if not hidden: l = {**l, **{n: l[n][l["visible"]] for n in ("xyz", "uv", "visible")}}
        if len(l["uv"]) > 1: keep.append(l)
    return sorted(keep, key=lambda l: -l["offset"])
def across(uv, rows):
    """x of a line of the picture at given rows, not a number where it does not reach. Where it passes a row twice, the piece nearer to its start counts."""
    y, x = uv[:, 1], uv[:, 0]; out = np.full(len(rows), np.nan)
    for i in range(len(y) - 2, -1, -1):
        a, b = sorted((y[i], y[i + 1])); on = (rows >= a) & (rows <= b)
        if on.any(): out[on] = x[i] + (rows[on] - y[i]) * ((x[i + 1] - x[i]) / (y[i + 1] - y[i]) if y[i + 1] != y[i] else 0)
    return out

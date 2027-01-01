"""Maps in the formats that others read.

    env.map.save("town.osm")                       # Lanelet2: lanelets that share their borders, lights, right of way, crosswalks
    env.map.save("town.xodr")                      # OpenDRIVE 1.7
    env.map.save("town.geojson")                   # GeoJSON (WGS 84)
    m = standards.read_lanelet2("other.osm")       # a Map; streetloom.make(map="other.osm") drives on it
    python -m streetloom.standards town.osm town.xodr

`origin` is the latitude and longitude of the point (0, 0) of the map. By default it is the place of the map that was driven, as for one from OpenStreetMap; maps made here have none, and get 49, 8.4 by convention.
Where a map came from OpenStreetMap, its credit goes into every file."""
import json, math, os, re, sys
from collections import defaultdict
from xml.sax.saxutils import quoteattr
import numpy as np
from .hdmap import Map, beside, heading, length, resample

ORIGIN = (49., 8.4); _A, _F, _K = 6378137., 1 / 298.257223563, .9996
def _series():
    n = _F / (2 - _F); a = _A / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64); return n, a, (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240), (n / 2 - 2 * n ** 2 / 3 + 37 * n ** 3 / 96, n ** 2 / 48 + n ** 3 / 15, 17 * n ** 3 / 480), (2 * n - 2 * n ** 2 / 3 - 2 * n ** 3, 7 * n ** 2 / 3 - 8 * n ** 3 / 5, 56 * n ** 3 / 15)
def to_utm(lat, lon, zone):
    """East and north in metres (WGS 84), good to a millimetre inside a zone."""
    n, a, al, _, _ = _series(); p, l = np.radians(lat), np.radians(np.asarray(lon) - (zone * 6 - 183)); s = np.sin(p); e = 2 * math.sqrt(n) / (1 + n); t = np.sinh(np.arctanh(s) - e * np.arctanh(e * s)); x, y = np.arctan2(t, np.cos(l)), np.arctanh(np.sin(l) / np.sqrt(1 + t * t))
    return 5e5 + _K * a * (y + sum(c * np.cos(2 * j * x) * np.sinh(2 * j * y) for j, c in enumerate(al, 1))), _K * a * (x + sum(c * np.sin(2 * j * x) * np.cosh(2 * j * y) for j, c in enumerate(al, 1)))
def from_utm(east, north, zone):
    n, a, _, be, de = _series(); x, y = np.asarray(north) / (_K * a), (np.asarray(east) - 5e5) / (_K * a); u = x - sum(c * np.sin(2 * j * x) * np.cosh(2 * j * y) for j, c in enumerate(be, 1)); v = y - sum(c * np.cos(2 * j * x) * np.sinh(2 * j * y) for j, c in enumerate(be, 1)); q = np.arcsin(np.sin(u) / np.cosh(v))
    return np.degrees(q + sum(c * np.sin(2 * j * q) for j, c in enumerate(de, 1))), zone * 6 - 183 + np.degrees(np.arctan2(np.sinh(v), np.cos(u)))
class Plane:
    """Metres of the map, east and north, to latitude and longitude, as the UtmProjector of Lanelet2 does it."""
    def __init__(self, origin=ORIGIN): self.origin = tuple(map(float, origin)); self.zone = int((self.origin[1] + 180) // 6) + 1; self.e, self.n = map(float, to_utm(*self.origin, self.zone))
    def out(self, x, y): return from_utm(np.asarray(x) + self.e, np.asarray(y) + self.n, self.zone)
    def back(self, lat, lon): e, n = to_utm(np.asarray(lat), np.asarray(lon), self.zone); return e - self.e, n - self.n

def provenance(path):
    """Where on earth the point (0, 0) of an OpenDRIVE file lies, and whom its data belongs to: `place` and `credit`, or None."""
    with open(path, encoding="utf8", errors="replace") as f: head = f.read(20000)
    c = re.search(r"<!--\s*([^<]*OpenStreetMap[^<]*?)\s*-->", head); g = re.search(r"<geoReference>(.*?)</geoReference>", head, re.S); g = g.group(1) if g else ""
    k = {a: b for a, b in re.findall(r"\+(\w+)=([^\s\]]+)", g)}; o = re.search(r"<offset\b([^>]*)>", head); o = {a: float(b) for a, b in re.findall(r'\b(x|y|hdg)="([^"]+)"', o.group(1))} if o else {}; place = None
    try:
        if k.get("proj") == "tmerc" and not o and "lat_0" in k and "lon_0" in k and all(abs(float(k.get(n, d)) - d) < 1e-9 for n, d in (("k", 1.), ("x_0", 0.), ("y_0", 0.))): place = [float(k["lat_0"]), float(k["lon_0"])]
        if k.get("proj") == "utm" and o and not o.get("hdg"): place = [float(v) for v in from_utm(o["x"], o["y"], int(k["zone"]))]
    except (KeyError, ValueError): pass
    return dict(place=place, credit=c.group(1) if c else None)
def _credit(m): return f"<!-- {m.credit} -->\n" if m.credit else ""

class _Net:
    """The lanes with only the links that hold in the plane: a city that repeats is cut open at its edges."""
    def __init__(self, m):
        self.map = m; off = np.array([*m.origin, 0.]); self.lanes = {k: dict(l, points=l["points"] - off) for k, l in m.lanes.items()}; near = lambda a, b: np.linalg.norm(self.lanes[a]["points"][-1] - self.lanes[b]["points"][0]) < 1.5
        for k, l in self.lanes.items(): l["next"] = [n for n in l["next"] if near(k, n)]; l["prev"] = [n for n in l["prev"] if near(n, k)]
        gone = {k for k, l in self.lanes.items() if l["junction"] is not None and not (l["next"] and l["prev"])}
        for k in gone: del self.lanes[k]
        for k, l in self.lanes.items():
            for s in ("next", "prev"): l[s] = [n for n in l[s] if n not in gone]
            for s in ("left", "right"):
                b = l[s]
                if b and (b["lane"] not in self.lanes or not self._beside(l, self.lanes[b["lane"]])): l[s] = None
        self.lines = defaultdict(list)
        for q in m.marks:
            if q["kind"] == "line":
                p = q["points"] - off
                for side in ("left", "right"):
                    if q[side] in self.lanes: self.lines[q[side]].append((side, dict(q, points=p)))
        self.off = off; self.lights = {k: dict(l, point=np.array(l["point"]) - off, ways=[w for w in m.governs[k] if w in self.lanes]) for k, l in m.lights.items()}; self.signs = [dict(s, point=np.array(s["point"]) - off) for s in m.signs.values()]; self.crossings = [dict(c, points=c["points"] - off, outline=c["outline"] - off) for c in m.crossings]; self.walks = [dict(w, points=w["points"] - off) for w in m.walks]; self.stops = [q["points"] - off for q in m.marks if q["kind"] == "stop_line"]
    @staticmethod
    def _beside(a, b): p, q = a["points"], b["points"]; return np.linalg.norm(q[:, :2] - p[len(p) // 2, :2], axis=1).min() < (a["width"] + b["width"]) * .75 + 1.5
    def side(self, lane, left):
        """The lines painted along one border of a lane, each along the lane."""
        l = self.lanes[lane]; border = beside(l["points"], l["width"] / 2 * (1 if left else -1)); out = []
        for _, q in self.lines[lane]:
            p = q["points"]; k = len(p) // 2; i = np.linalg.norm(border[:, :2] - p[k, :2], axis=1).argmin()
            if np.linalg.norm(border[i, :2] - p[k, :2]) < 1.2: turn = math.cos(heading(p)[k] - heading(border)[i]) < 0; out.append(dict(q, points=p[::-1] if turn else p, style={"solid_dashed": "dashed_solid", "dashed_solid": "solid_dashed"}.get(q["style"], q["style"]) if turn else q["style"], turned=turn))
        return sorted(out, key=lambda q: np.linalg.norm(border[:, :2] - q["points"][0, :2], axis=1).argmin())
def _st(p, at):
    """Where a point lies along a line: metres along it, metres to the left, number of the piece."""
    a, b = p[:-1, :2], p[1:, :2]; d = b - a; n = np.maximum((d * d).sum(1), 1e-12); t = np.clip(((at[:2] - a) * d).sum(1) / n, 0, 1); q = a + d * t[:, None]; w = np.linalg.norm(at[:2] - q, axis=1); i = int(w.argmin()); s = np.r_[0, np.cumsum(np.sqrt(n))]; side = d[i, 0] * (at[1] - q[i, 1]) - d[i, 1] * (at[0] - q[i, 0]); return float(s[i] + t[i] * math.sqrt(n[i])), float(math.copysign(w[i], side)), i

def _pavements(walks):
    """Pavements as a middle line and a width. People walk on two tracks, at 35 % and 65 % of the width."""
    v = [np.asarray(w["points"]) for w in walks if length(w["points"]) > .5]; mid = np.array([p[:, :2].mean(0) for p in v]).reshape(-1, 2); done, out = set(), []
    for i, p in enumerate(v):
        if i in done: continue
        best = None; c = resample(p, 3)[1]
        for j in np.flatnonzero(np.linalg.norm(mid - mid[i], axis=1) < 3):
            if j <= i or j in done or abs(length(v[j]) - length(p)) > 2 + .1 * length(p): continue
            d = _st(v[j], c)[1]
            if .25 < abs(d) < 1.6 and (best is None or abs(d) < best[0]): best = abs(d), j
        done.add(i)
        if best is None: out.append((p, 2.)); continue
        q = v[best[1]]; done.add(best[1]); q = q[::-1] if np.linalg.norm(q[0] - p[0]) > np.linalg.norm(q[-1] - p[0]) else q; n = max(len(p), len(q)); out.append(((resample(p, n) + resample(q, n)) / 2, best[0] / .3))
    return out

# ---- Lanelet2
class _Join:
    """Things that are the same thing, some of them the other way round."""
    def __init__(self): self.up = {}
    def find(self, a):
        turn = False
        while a in self.up: a, t = self.up[a]; turn ^= t
        return a, turn
    def join(self, a, b, turn=False):
        (x, s), (y, t) = self.find(a), self.find(b)
        if x != y: self.up[y] = x, s ^ t ^ turn
_WAY = {"solid": ("solid", 1), "dashed": ("dashed", 1), "double_solid": ("solid_solid", 1), "double_dashed": ("dashed", 1), "solid_dashed": ("solid_dashed", 1), "dashed_solid": ("dashed_solid", 1), "dots": ("dashed", 1)}
def write_lanelet2(m, path, origin=None):
    """Lanelet2. Neighbours share a line, and lanes that follow each other share its ends, so that Lanelet2 finds who is beside and who comes next. Each point also has local_x, local_y and ele, as Autoware wants them."""
    net = _Net(m); J, N = _Join(), _Join(); plane = Plane(origin or m.place or ORIGIN); nodes, ways, rels = [], [], []; count = [0]
    def new(): count[0] += 1; return count[0]
    for k, l in net.lanes.items():
        b = l["left"]
        if b:
            o = net.lanes[b["lane"]]; mine, its = beside(l["points"], l["width"] / 2)[[0, -1]], beside(o["points"], o["width"] / 2 * (-1 if b["same_direction"] else 1))[[0, -1]][::1 if b["same_direction"] else -1]
            if np.linalg.norm(mine - its, axis=1).max() > .7: continue                           # beside each other for a part of the way only: no line in common
            if b["same_direction"] and o["right"] and o["right"]["lane"] == k: J.join((k, "L"), (b["lane"], "R"))
            elif not b["same_direction"] and o["left"] and o["left"]["lane"] == k: J.join((k, "L"), (b["lane"], "L"), True)
    def end(k, s, last): r, turn = J.find((k, s)); return r, last ^ turn
    for k, l in net.lanes.items():
        for n in l["next"]:
            for s in "LR": N.join(end(k, s, True), end(n, s, False))
    points, made = {}, {}
    def node(p):
        i = new(); la, lo = plane.out(p[0], p[1]); nodes.append(f'  <node id="{i}" version="1" lat="{float(la):.11f}" lon="{float(lo):.11f}">\n    <tag k="local_x" v="{p[0]:.4f}"/>\n    <tag k="local_y" v="{p[1]:.4f}"/>\n    <tag k="ele" v="{p[2]:.4f}"/>\n  </node>'); return i
    def way(refs, tags): i = new(); ways.append((i, refs, tags)); return i
    def rel(members, tags): i = new(); rels.append((i, members, tags)); return i
    def border(k, s):
        (r, side), turn = J.find((k, s))
        if (r, side) not in made:
            l = net.lanes[r]; p = beside(l["points"], l["width"] / 2 * (1 if side == "L" else -1)); refs = []
            for e, q in ((False, p[0]), (True, p[-1])):
                a = N.find(((r, side), e))[0]
                if a not in points: points[a] = node(q)
                refs.append(points[a])
            marks = net.side(r, side == "L"); q = max(marks, key=lambda q: length(q["points"]), default=None); tags = dict(type="virtual") if l["junction"] is not None else dict(type="road_border")
            if q is not None: tags = dict(type="line_thick" if q["width"] > .2 else "line_thin", subtype=_WAY[q["style"]][0], color=q["color"], width=f"{q['width']:.2f}")
            elif l["left" if side == "L" else "right"]: tags = dict(type="virtual")
            made[r, side] = way([refs[0], *map(node, p[1:-1]), refs[1]], tags)
        return made[r, side]
    let = {}; stops = {}; rules = defaultdict(list); turn = dict(none=None, straight="straight", left="left", right="right"); by = defaultdict(list)
    def stop(before):
        if before not in stops:
            l = net.lanes[before]; at = l["points"][-1] if l["stop"] is None else np.array([np.interp(l["stop"], np.r_[0, np.cumsum(np.linalg.norm(np.diff(l["points"], axis=0), axis=1))], l["points"][:, i]) for i in range(3)]); a = heading(l["points"])[-1]; side = np.array([-math.sin(a), math.cos(a), 0]) * l["width"] / 2; stops[before] = way([node(at + side), node(at - side)], dict(type="stop_line", subtype="solid", color="white"))
        return stops[before]
    for k, v in net.lights.items():
        if not v["ways"]: continue
        a = v["yaw"]; s = np.array([-math.sin(a), math.cos(a), 0]) * .2; p = v["point"] + [0, 0, 2.6]; w = way([node(p + s), node(p - s)], dict(type="traffic_light", subtype="red_yellow_green", height="0.9"))
        for q in sorted({b for i in v["ways"] for b in net.lanes[i]["prev"]}): rules[q].append(("traffic_light", w))
    regs = defaultdict(list)
    for q, v in rules.items():
        r = rel([("way", w, "refers") for _, w in v] + [("way", stop(q), "ref_line")], dict(type="regulatory_element", subtype="traffic_light"))
        for i in net.lanes[q]["next"]: regs[i].append(r)
    for k, l in net.lanes.items():
        if l["junction"] is not None: by[l["junction"]].append(k)
    ids = {k: new() for k in net.lanes}; plates = []
    for g in net.signs:
        if g["type"] in _SIGN: a = np.array([math.cos(g["yaw"]), math.sin(g["yaw"]), 0]) * .3; p = g["point"] + [0, 0, 2.2]; v, f = _SIGN[g["type"]]; plates.append((g["type"], g["point"], way([node(p - a), node(p + a)], dict(type="traffic_sign", subtype=f"de{v}" + (f"-{f}" if f > 0 else ""), height="0.7"))))
    for j, v in by.items():
        for rule in ("yield", "stop"):
            low, high = [k for k in v if net.lanes[k]["rule"] == rule], [k for k in v if net.lanes[k]["rule"] == "free"]
            for before in sorted({b for k in low for b in net.lanes[k]["prev"]}):
                mine = [k for k in low if before in net.lanes[k]["prev"]]; r = rel([("relation", ids[k], "yield") for k in mine] + [("relation", ids[k], "right_of_way") for k in high] + [("way", stop(before), "ref_line")], dict(type="regulatory_element", subtype="right_of_way")); [regs[k].append(r) for k in mine]
                sign = min((q for q in plates if q[0] == rule), key=lambda q: np.linalg.norm(q[1] - net.lanes[before]["points"][-1]), default=None)
                if sign and np.linalg.norm(sign[1] - net.lanes[before]["points"][-1]) < 15: r = rel([("way", sign[2], "refers"), ("way", stop(before), "ref_line")] + [("relation", ids[k], "yield") for k in mine], dict(type="regulatory_element", subtype="traffic_sign")); [regs[k].append(r) for k in mine]
    for k, l in net.lanes.items():
        tags = dict(type="lanelet", subtype="road", location="urban", one_way="yes", **{"participant:vehicle": "yes"}, speed_limit=f"{l['speed_limit'] * 3.6:.0f}" if l["speed_limit"] else None, turn_direction=turn[l["turn"]], streetloom_junction=l["junction"]); rels.append((ids[k], [("way", border(k, "L"), "left"), ("way", border(k, "R"), "right")] + [("relation", r, "regulatory_element") for r in regs[k]], tags))
    for c in net.crossings:
        if not any(k in net.lanes for k in c["lanes"]): continue
        o = [node(p) for p in c["outline"]]; rel([("way", way([o[0], o[1]], dict(type="pedestrian_marking")), "left"), ("way", way([o[3], o[2]], dict(type="pedestrian_marking")), "right")], dict(type="lanelet", subtype="crosswalk", location="urban", one_way="no", **{"participant:pedestrian": "yes"}, speed_limit="10"))
    for p, w in _pavements(net.walks): rel([("way", way([node(q) for q in beside(p, h)], dict(type="virtual")), n) for h, n in ((w / 2, "left"), (-w / 2, "right"))], dict(type="lanelet", subtype="walkway", location="urban", one_way="no", **{"participant:pedestrian": "yes"}, speed_limit="10"))
    tag = lambda t: "".join(f"\n    <tag k={quoteattr(k)} v={quoteattr(str(v))}/>" for k, v in t.items() if v is not None)
    with open(path, "w", encoding="utf8", newline="\n") as f:
        f.write(f'<?xml version="1.0" encoding="UTF-8"?>\n{_credit(m)}<osm version="0.6" generator="Streetloom">\n  <MetaInfo format_version="1.0" map_version="1"/>\n' + "\n".join(nodes) + "\n")
        for i, r, t in ways: f.write(f'  <way id="{i}" version="1">' + "".join(f'\n    <nd ref="{q}"/>' for q in r) + tag(t) + "\n  </way>\n")
        for i, r, t in rels: f.write(f'  <relation id="{i}" version="1">' + "".join(f'\n    <member type="{a}" ref="{b}" role="{c}"/>' for a, b, c in r) + tag(t) + "\n  </relation>\n")
        f.write("</osm>\n")
    return path

def is_lanelet2(path):
    """Whether an .osm file is a Lanelet2 map and not one of OpenStreetMap."""
    import re
    with open(path, encoding="utf8", errors="replace") as f: return any(re.search(r"""k=['"]type['"]\s+v=['"]lanelet['"]""", l) for l in f)
_STYLE = {"solid": "solid", "dashed": "dashed", "solid_solid": "double_solid", "solid_dashed": "solid_dashed", "dashed_solid": "dashed_solid"}
def read_lanelet2(path, origin=None):
    """A Map from a Lanelet2 file: its lanelets for vehicles, their lines, crosswalks, lights and right of way. `local_x` and `local_y` are used where every point has them, else latitude and longitude around `origin` (by default the mean
    of all points). What makes a junction is not in the file: lanelets that branch, meet or cross each other form one. The timing of the lights is made up, one phase for each pair of opposite directions."""
    import xml.etree.ElementTree as E
    root = E.parse(path).getroot(); tags = lambda e: {t.get("k"): t.get("v") for t in e.findall("tag")}; raw = {n.get("id"): (float(n.get("lat") or 0), float(n.get("lon") or 0), tags(n)) for n in root.findall("node")}
    if not raw: raise ValueError(f"{path} holds no points")
    if all("local_x" in t and "local_y" in t for _, _, t in raw.values()): at = {k: np.array([float(t["local_x"]), float(t["local_y"]), float(t.get("ele") or 0)]) for k, (_, _, t) in raw.items()}
    else:
        o = origin or tuple(np.mean([v[:2] for v in raw.values()], 0)); plane = Plane(o); at = {}
        for k, (la, lo, t) in raw.items(): x, y = plane.back(la, lo); at[k] = np.array([float(x), float(y), float(t.get("ele") or 0)])
    ways = {w.get("id"): ([n.get("ref") for n in w.findall("nd")], tags(w)) for w in root.findall("way")}; rel = {r.get("id"): ([(m.get("type"), m.get("ref"), m.get("role")) for m in r.findall("member")], tags(r)) for r in root.findall("relation")}
    def side(members, role):
        """The nodes of one border, its pieces put in order, and the ways it is made of."""
        w = [ref for kind, ref, r in members if kind == "way" and r == role and ref in ways and len(ways[ref][0]) > 1]
        if not w: return None
        line = list(ways[w[0]][0]); rest = w[1:]
        while rest:
            for k in rest:
                q = ways[k][0]
                if q[0] == line[-1]: line += q[1:]
                elif q[-1] == line[-1]: line += q[-2::-1]
                elif q[-1] == line[0]: line = q[:-1] + line
                elif q[0] == line[0]: line = q[:0:-1] + line
                else: continue
                rest.remove(k); break
            else: break
        return line, w
    lets, crossings, walks = {}, [], []
    for i, (mem, t) in rel.items():
        if t.get("type") != "lanelet": continue
        L, R = side(mem, "left"), side(mem, "right")
        if not L or not R: continue
        p, q = (np.array([at[n] for n in s[0]]) for s in (L, R))
        if np.linalg.norm(p[0] - q[0]) + np.linalg.norm(p[-1] - q[-1]) > np.linalg.norm(p[0] - q[-1]) + np.linalg.norm(p[-1] - q[0]): R = R[0][::-1], R[1]; q = q[::-1]
        n = max(2, math.ceil(max(length(p), length(q)) / 2) + 1); a, b = resample(p, n), resample(q, n); d, e = np.diff(a[:, :2], axis=0), (b - a)[:-1, :2]
        if np.sum(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]) > 0: L, R, p, q, a, b = (L[0][::-1], L[1]), (R[0][::-1], R[1]), p[::-1], q[::-1], a[::-1], b[::-1]                # the left border is on the left
        wide = float(np.median(np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2).min(1)))
        if t.get("subtype") == "walkway": walks += [(a + b) / 2 + (b - a) * f for f in (-.15, .15)]; continue
        if t.get("subtype") == "crosswalk": crossings.append(np.array([(p[0] + q[0]) / 2, (p[-1] + q[-1]) / 2])); continue
        if t.get("subtype") not in ("road", "highway", "play_street", "bus_lane", None) or t.get("participant:vehicle") == "no": continue
        lets[i] = dict(L=L, R=R, points=(a + b) / 2, width=wide, tags=t, rules=[ref for k, ref, r in mem if k == "relation" and r == "regulatory_element" and ref in rel])
    if not lets: raise ValueError(f"{path} holds no lanelets for vehicles")
    num = {k: i for i, k in enumerate(lets)}; starts, ends = defaultdict(list), defaultdict(list)
    for k, l in lets.items(): starts[l["L"][0][0], l["R"][0][0]].append(k); ends[l["L"][0][-1], l["R"][0][-1]].append(k)
    for k, l in lets.items(): l["next"], l["prev"] = starts[l["L"][0][-1], l["R"][0][-1]], ends[l["L"][0][0], l["R"][0][0]]
    use = defaultdict(list)
    for k, l in lets.items():
        for s in "LR":
            for w in l[s][1]: use[w].append((k, s))
    def speed(t):
        v = str(t.get("speed_limit") or "50").split(); f = {"mph": .44704, "mps": 1., "m/s": 1.}.get(v[1].lower() if len(v) > 1 else "", 1 / 3.6)
        try: return float(v[0]) * f
        except ValueError: return 13.89
    # ways through junctions: whoever branches, meets or is told where it turns; those that touch belong together
    way = {k for k, l in lets.items() if "streetloom_junction" in l["tags"] or l["tags"].get("turn_direction") in ("left", "right", "straight") or len(l["next"]) == 1 and len(l["prev"]) == 1 and (len(lets[l["prev"][0]]["next"]) > 1 or len(lets[l["next"][0]]["prev"]) > 1)}; way = {k for k in way if lets[k]["next"] and lets[k]["prev"]}; J = _Join(); v = sorted(way, key=num.get); boxes = {k: (lets[k]["points"][:, :2].min(0), lets[k]["points"][:, :2].max(0)) for k in v}
    for i, a in enumerate(v):
        for b in v[:i]:
            if "streetloom_junction" in lets[a]["tags"]:
                if lets[a]["tags"]["streetloom_junction"] == lets[b]["tags"].get("streetloom_junction"): J.join(a, b)
                continue
            if (boxes[a][0] < boxes[b][1] + .5).all() and (boxes[b][0] < boxes[a][1] + .5).all() and (set(lets[a]["next"]) & set(lets[b]["next"]) or set(lets[a]["prev"]) & set(lets[b]["prev"]) or np.linalg.norm(lets[a]["points"][:, None, :2] - lets[b]["points"][None, :, :2], axis=2).min() < 1.2 and abs(lets[a]["points"][:, 2].mean() - lets[b]["points"][:, 2].mean()) < 2.5): J.join(a, b)
    groups = {}
    for k in v: groups.setdefault(J.find(k)[0], []).append(k)
    junction = {k: i for i, g in enumerate(groups.values()) for k in g}; rule, lit = {}, defaultdict(list)
    for k, l in lets.items():
        for r in l["rules"]:
            mem, t = rel[r]; what = t.get("subtype")
            if what == "traffic_light": lit[r].append(k)
            if what == "right_of_way" and any(ref == k and role == "yield" for _, ref, role in mem): rule.setdefault(k, "yield")
            if what in ("traffic_sign", "all_way_stop") and (what == "all_way_stop" or any("206" in ways[ref][1].get("subtype", "") or "R1-1" in ways[ref][1].get("subtype", "") or "stop" in ways[ref][1].get("subtype", "") for kind, ref, role in mem if kind == "way" and role == "refers" and ref in ways)): rule[k] = "stop"
    lights, phase, phases, seen = [], {}, defaultdict(list), set()
    for r, ks in lit.items():
        ks = [w for k in ks for w in ([k] if k in way else [n for n in lets[k]["next"] if n in way])]
        if not ks: continue
        j = junction[ks[0]]; a = float(heading(lets[ks[0]]["points"])[0]); n = next((i for i, h in enumerate(phases[j]) if abs(math.sin(a - h)) < .6), None)
        if n is None: n = len(phases[j]); phases[j].append(a)
        for k in ks: phase[k] = n
        for kind, ref, role in rel[r][0]:
            if kind == "way" and role == "refers" and ref in ways and ref not in seen: seen.add(ref); p = np.mean([at[q] for q in ways[ref][0]], 0); lights.append(dict(id=10 ** 6 + len(lights), arm=2 * 10 ** 6 + len(lights), junction=j, phase=n, yaw=a, point=[p[0], p[1], p[2] - 2.6]))
    def turn(p): h = np.unwrap(heading(p)); d = h[-1] - h[0]; return "left" if d > .5 else "right" if d < -.5 else "straight"
    def may(w, along, n):
        """May one cross this line from the lane beside it? `dashed_solid` is dashed on the left, seen along the line, and is crossed from left to right only."""
        refs, t = ways[w]; kind = t.get("subtype", ""); back = refs[0] in along and refs[-1] in along and list(along).index(refs[0]) > list(along).index(refs[-1]); return kind == "dashed" or kind == ("dashed_solid" if (n == "right") != back else "solid_dashed")
    lanes = []
    for k, l in lets.items():
        s = {}
        for n, me in (("left", "L"), ("right", "R")):
            o = next(((q, z) for w in l[me][1] for q, z in use[w] if q != k), None); s[n] = None
            if o and k not in way: same = o[1] != me; s[n] = dict(lane=num[o[0]], same_direction=same, change=same and any(may(w, l[me][0], n) for w in l[me][1]))
        ruled = [n for n in l["next"] if n in way and (n in phase or n in rule)]
        lanes.append(dict(id=num[k], junction=junction.get(k), turn=turn(l["points"]) if k in way else "none", width=l["width"], speed_limit=speed(l["tags"]), stop=max(0., length(l["points"]) - .5) if ruled else None, phase=phase.get(k), rule="light" if k in phase else rule.get(k, "free") if k in way else "free", next=[num[n] for n in l["next"]], prev=[num[n] for n in l["prev"]], left=s["left"], right=s["right"], crossings=[], points=l["points"].tolist()))
    marks = []
    for w, (refs, t) in ways.items():
        if t.get("type") not in ("line_thin", "line_thick") or len(refs) < 2: continue
        o = use[w]; right = next((k for k, z in o if z == "L"), None); left = next((k for k, z in o if k != right), None); p = np.array([at[n] for n in refs]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; dash = [3., 5.] if "dashed" in t.get("subtype", "") else [1., 0.]; marks.append(dict(id=len(marks), kind="line", style=_STYLE.get(t.get("subtype"), "solid"), color=t.get("color") if t.get("color") in ("white", "yellow") else "white", width=float(t.get("width") or (.12 if t["type"] == "line_thin" else .25)), dash=dash, left=num.get(left), right=num.get(right), s=s.tolist(), points=p.tolist()))
    out = []
    line = [np.array(l["points"])[:, :2] for l in lanes]; mid = np.array([q.mean(0) for q in line]); reach = np.array([np.linalg.norm(q - c, axis=1).max() for q, c in zip(line, mid)])
    for i, p in enumerate(crossings):
        c = p.mean(0)[:2]; far = length(p) / 2; d = (p[1] - p[0])[:2] / max(2 * far, 1e-9); hit = []
        for k in np.flatnonzero(np.linalg.norm(mid - c, axis=1) < reach + far + 1):
            q = line[k] - c; along, side = q @ d, q[:, 0] * d[1] - q[:, 1] * d[0]; n = np.flatnonzero(np.diff(np.sign(side)) != 0)
            if len(n) and np.abs(along[n]).min() < far: hit.append(lanes[k]["id"])
        out.append(dict(id=i, light=None, lanes=hit, points=p.tolist()))
    signs = []; plate = {**{f"{q}": n for n, (v, f) in _SIGN.items() for q in (f"de{v}" + (f"-{f}" if f > 0 else ""), f"de{v}{f}" if f > 0 else f"de{v}")}, "usR1-1": "stop", "usR1-2": "yield", "stop": "stop", "yield": "yield", "right_of_way": "yield"}
    for refs, t in ways.values():
        if t.get("type") == "traffic_sign" and len(refs) > 1 and (n := plate.get(t.get("subtype"))): a, b = at[refs[0]], at[refs[-1]]; c = (a + b) / 2; signs.append(dict(id=3 * 10 ** 6 + len(signs), type=n, yaw=math.atan2(b[1] - a[1], b[0] - a[0]), point=[c[0], c[1], c[2] - 2.2]))
    for l in lanes:                                                                              # whoever must give way sees why
        what = next((lanes[n]["rule"] for n in l["next"] if lanes[n]["rule"] in ("yield", "stop")), None); p = np.array(l["points"])
        if what and not any(q["type"] == what and np.hypot(q["point"][0] - p[-1, 0], q["point"][1] - p[-1, 1]) < 12 for q in signs): a = float(heading(p)[-1]); w = l["width"] / 2 + .8; signs.append(dict(id=3 * 10 ** 6 + len(signs), type=what, yaw=a - math.pi / 2, point=[p[-1, 0] + math.sin(a) * w - math.cos(a), p[-1, 1] - math.cos(a) * w - math.sin(a), p[-1, 2]]))
    every = np.concatenate([l["points"] for l in lets.values()]); size = float(np.ptp(every[:, :2], axis=0).max()) + 200
    k = next(iter(raw)); la, lo, _ = raw[k]; place = None                                                           # where (0, 0) lies: from one point that is known in both ways
    if la or lo: z = int((lo + 180) // 6) + 1; a, b = to_utm(la, lo, z); place = [float(v) for v in from_utm(float(a) - at[k][0], float(b) - at[k][1], z)]
    with open(path, encoding="utf8", errors="replace") as f: credit = re.search(r"<!--\s*([^<]*OpenStreetMap[^<]*?)\s*-->", f.read(4000))
    return Map(dict(size=size, repeats=False, place=place, credit=credit.group(1) if credit else None, origin=[0., 0.], lanes=lanes, marks=marks, crossings=out, walks=[dict(id=i, points=w.tolist()) for i, w in enumerate(walks)], junctions=[dict(id=i, phases=max(1, len(phases[i])), offset=0., center=np.concatenate([lets[k]["points"] for k in g])[:, :2].mean(0).tolist(), radius=float(max(np.ptp(np.concatenate([lets[k]["points"] for k in g])[:, :2], axis=0))) / 2, lanes=[num[k] for k in g]) for i, g in enumerate(groups.values())], lights=lights, signs=signs))

# ---- OpenDRIVE
_MARK = {"solid": "solid", "dashed": "broken", "double_solid": "solid solid", "double_dashed": "broken broken", "solid_dashed": "solid broken", "dashed_solid": "broken solid", "dots": "botts dots"}
_SIGN = {"yield": ("205", -1), "stop": ("206", -1), "speed_limit_30": ("274", 30), "speed_limit_40": ("274", 40), "speed_limit_50": ("274", 50), "no_entry": ("267", -1), "one_way": ("220", -1), "no_parking": ("283", -1), "parking": ("314", -1), "pedestrian_crossing": ("350", -1)}
def _ends(p):
    """The direction of a line at its first and at its last point."""
    p = np.asarray(p, float); p = p[np.r_[True, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-4], :2]; d = p[-1] - p[0]
    if np.abs((p - p[0]) @ np.array([-d[1], d[0]])).max() < .01 * max(np.hypot(*d), 1e-9): return (math.atan2(d[1], d[0]),) * 2
    t = np.gradient(p, np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))], axis=0, edge_order=2); return math.atan2(*t[0, ::-1]), math.atan2(*t[-1, ::-1])
def _curve(p, first=None, last=None):
    """A line as pieces that meet without a kink: for each s, x, y, heading, length, the coefficients of u and v (None: straight) and those of the height; and the line they follow. `first`, `last`: its direction at the ends."""
    p = p[np.r_[True, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-4]]; d = p[-1, :2] - p[0, :2]; L = float(np.hypot(*d)); off = np.abs((p[:, :2] - p[0, :2]) @ np.array([-d[1], d[0]]) / max(L, 1e-9)).max(); seg = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]; n = len(p); t = np.gradient(p, s, axis=0, edge_order=2 if n > 2 else 1); t[:, :2] /= np.maximum(np.linalg.norm(t[:, :2], axis=1, keepdims=True), 1e-9); out = []; at = 0.; way = math.atan2(d[1], d[0])
    for i, a in ((0, first), (-1, last)):
        if a is not None: t[i, :2] = math.cos(a), math.sin(a); off = max(off, abs(math.remainder(a - way, 2 * math.pi)) * 10)      # a straight line only if it also leaves and arrives straight
    k = sorted({0, n - 1, *range(4, n - 2, 4)})
    for a, b in zip(k[:-1], k[1:]):
        l = float(s[b] - s[a]); h = math.atan2(*(d[::-1] if off < .01 else t[a, 1::-1])); c, q = math.cos(h), math.sin(h); e = p[b, :2] - p[a, :2]; e = np.array([e[0] * c + e[1] * q, e[1] * c - e[0] * q])
        if off < .01: poly, long = None, float(e[0])
        else:
            f = np.array([t[b, 0] * c + t[b, 1] * q, t[b, 1] * c - t[b, 0] * q]) * l; g = np.array([l, 0.]); C = 3 * e - 2 * g - f; D = g + f - 2 * e; poly = [np.array([0, g[i], C[i], D[i]]) for i in (0, 1)]; r = np.linspace(0, 1, 201); r = (r[1:] + r[:-1]) / 2; long = float(np.hypot(*(w[1] + 2 * w[2] * r + 3 * w[3] * r * r for w in poly)).mean())
        dz = p[b, 2] - p[a, 2]; za, zb = t[a, 2], t[b, 2]; out.append((at, p[a, 0], p[a, 1], h, long, poly, (p[a, 2], za, (3 * dz / long - 2 * za - zb) / long, (za + zb - 2 * dz / long) / long ** 2))); at += long
    return out, at
def write_opendrive(m, path, origin=None, signals=None):
    """OpenDRIVE 1.7. Lanes side by side become one road, each way through a junction a road of its own. Lanes keep one width along a road; through a junction they go over from the width before to the width after. Which light turns green with which is kept, how long it stays so has no place in the format. `signals`: a dict that is filled with the id of the signal for every light."""
    net = _Net(m); L = net.lanes; F = lambda v: repr(round(float(v), 9) + 0.); road, where, roads = 0, {}, []; done = set()
    def mutual(a, side):
        b = L[a][side]
        if not b: return None
        o = L[b["lane"]]; back = o["right" if side == "left" else "left"] if b["same_direction"] else o[side]; la, lb = length(L[a]["points"]), length(o["points"]); return (b["lane"], b["same_direction"]) if back and back["lane"] == a and abs(la - lb) < .15 * max(la, lb) + 1 else None
    def row(a):
        v = [a]
        while (n := mutual(v[-1], "right")) and n[1] and n[0] not in v and n[0] not in done: v.append(n[0])
        return v
    for k in L:
        if k in done: continue
        if L[k]["junction"] is not None: rows = [[k], []]
        else:
            a = k; seen = {k}
            while (n := mutual(a, "left")) and n[1] and n[0] not in seen and n[0] not in done: a = n[0]; seen.add(a)
            rows = [row(a), []]; n = mutual(a, "left")
            if n and not n[1] and n[0] not in done:
                p, q = beside(L[a]["points"], L[a]["width"] / 2), beside(L[n[0]]["points"], L[n[0]]["width"] / 2)
                if abs(_st(p, q[len(q) // 2])[1]) < .3: rows[1] = row(n[0])
        a = rows[0][0]; ref = beside(L[a]["points"], L[a]["width"] / 2); road += 1; roads.append(dict(id=road, rows=rows, ref=ref, junction=L[a]["junction"], signals=[], objects=[]))
        for sign, v in ((-1, rows[0]), (1, rows[1])):
            for i, q in enumerate(v, 1): where[q] = roads[-1], sign * i; done.add(q)
    known = {}; straight = lambda r: len(set(_ends(L[r["rows"][0][0]]["points"]))) == 1                  # the direction in which a lane begins (False) and ends (True): roads that meet must agree on it to meet without a gap
    for r in sorted(roads, key=lambda r: (r["junction"] is not None, not straight(r))):
        a = r["rows"][0][0]; l = L[a]; p = np.asarray(l["points"], float); h = list(_ends(p)); wide = [l["width"]] * 2
        for i, v in enumerate((l["prev"], l["next"])):
            o = next((n for n in v if (n, not i) in known and np.hypot(*(np.asarray(L[n]["points"])[-1 if not i else 0, :2] - p[-i, :2])) < .05), None)
            if o is not None: h[i] = known[o, not i]; wide[i] = L[o]["width"] if r["junction"] is not None else wide[i]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))] / max(length(p), 1e-9); w = wide[0] + (wide[1] - wide[0]) * np.minimum(s / max(s[-1], 1e-9), 1); g = np.r_[h[0], heading(p)[1:-1], h[1]]; ref = p.copy(); ref[:, 0] -= np.sin(g) * w / 2; ref[:, 1] += np.cos(g) * w / 2
        r["ref"] = ref; r["wide"] = wide; r["geo"], r["len"] = _curve(ref, *h)
        for k in r["rows"][0]: known[k, False], known[k, True] = h
        for k in r["rows"][1]: known[k, False], known[k, True] = h[1] + math.pi, h[0] + math.pi
    def st(r, p): s, t, i = _st(r["ref"], p); return min(s * r["len"] / max(length(r["ref"][:, :]), 1e-9), r["len"]), t, float(heading(r["ref"])[min(i, len(r["ref"]) - 1)])
    paths = _pavements(net.walks); dots = [resample(p, max(2, math.ceil(length(p)) + 1)) for p, _ in paths]; every = np.concatenate(dots) if dots else np.zeros((0, 3)); of_path = np.repeat(np.arange(len(dots)), [len(d) for d in dots]); used = set(); driven = np.concatenate([resample(l["points"], max(2, math.ceil(length(l["points"]) / 2) + 1)) for l in L.values() if l["junction"] is None])
    for r in [r for r in roads if r["junction"] is None]:
        r["walk"] = [None, None]
        for n, v in enumerate(r["rows"]):
            if not len(every): continue
            if v: l = L[v[-1]]; b = resample(beside(l["points"], -l["width"] / 2), 11)[1:-1]; h = heading(b); hit = []
            else: b = resample(r["ref"], 11)[1:-1]; h = heading(b) + math.pi; hit = []                # the left of a road with one direction
            for q, a in zip(b, h):
                d = every[:, :2] - q[:2]; along, out = np.abs(d @ [math.cos(a), math.sin(a)]), d @ [math.sin(a), -math.cos(a)]; k = np.flatnonzero((along < .8) & (out > 0) & (out < 12) & (np.abs(every[:, 2] - q[2]) < 1.5))
                if len(k) and not v: g = driven[:, :2] - q[:2]; away = g @ [math.sin(a), -math.cos(a)]; k = k[:0] if ((np.abs(g @ [math.cos(a), math.sin(a)]) < 1.5) & (away > .5) & (away < out[k].min()) & (np.abs(driven[:, 2] - q[2]) < 1.5)).any() else k      # beyond the lanes of another road it is that road's
                if len(k): k = k[out[k].argmin()]; hit.append((out[k], of_path[k]))
            if len(hit) >= 5:
                o = float(np.median([d for d, _ in hit])); near = [k for d, k in hit if abs(d - o) < .4]
                if len(near) >= 5: w = float(np.median([paths[k][1] for k in near])); r["walk"][n] = max(0., o - w / 2), w; used |= set(near)
    for k, (p, w) in enumerate(paths):                                                           # round the corners, on their own
        if k in used or length(p) < 1.5: continue
        j = min(m.junctions.values(), key=lambda j: np.hypot(*(np.array(j["center"]) - net.off[:2] - p[:, :2].mean(0))), default=None)
        if j is None or np.hypot(*(np.array(j["center"]) - net.off[:2] - p[:, :2].mean(0))) > j["radius"] + 15: continue
        road += 1; ref = beside(p, w / 2); geo, long = _curve(ref); roads.append(dict(id=road, rows=[[], []], ref=ref, geo=geo, len=long, junction=j["id"], signals=[], objects=[], walk=[(0., w), None], bare=True))
    controllers, sig = {}, 0
    for k, l in net.lights.items():
        before = [b for w in l["ways"] for b in L[w]["prev"] if b in where]
        if not before: continue
        r, i = where[before[0]]; s, t, h = st(r, l["point"]); sig += 1; controllers.setdefault((l["junction"], l["phase"]), []).append(sig); signals is None or signals.update({k: str(sig)}); lanes = sorted({where[b][1] for b in before if where[b][0] is r}); turn = math.remainder(l["yaw"] - h - (0 if i < 0 else math.pi), 2 * math.pi)
        r["signals"].append(f'<signal s="{F(s)}" t="{F(t)}" id="{sig}" name="light {sig}" dynamic="yes" orientation="{"+" if i < 0 else "-"}" zOffset="2.6" country="OpenDRIVE" type="1000001" subtype="-1" value="-1" height="0.9" width="0.3" hOffset="{F(turn)}">' + "".join(f'<validity fromLane="{a}" toLane="{a}"/>' for a in lanes) + "</signal>")
        for r2 in {id(where[b][0]): where[b][0] for b in before if where[b][0] is not r}.values():        # the same light for lanes of another road
            v = sorted({where[b][1] for b in before if where[b][0] is r2}); r2["signals"].append(f'<signalReference s="{F(r2["len"] - .1 if v[0] < 0 else .1)}" t="{F(-1 if v[0] < 0 else 1)}" id="{sig}" orientation="{"+" if v[0] < 0 else "-"}">' + "".join(f'<validity fromLane="{a}" toLane="{a}"/>' for a in v) + "</signalReference>")
    plain = [r for r in roads if r["junction"] is None]; mids = np.array([r["ref"][:, :2].mean(0) for r in plain]).reshape(-1, 2); reach = np.array([np.linalg.norm(r["ref"][:, :2] - c, axis=1).max() for r, c in zip(plain, mids)])
    def nearest(p):
        best = None
        for i in np.argsort(np.linalg.norm(mids - p[:2], axis=1) - reach)[:12]:
            s, t, h = st(plain[i], p); inside = .01 < s < plain[i]["len"] - .01
            if best is None or (not inside, abs(t)) < best[0]: best = (not inside, abs(t)), plain[i], s, t, h
        return best[1:]
    for g in net.signs:
        if g["type"] not in _SIGN or not plain: continue
        r, s, t, h = nearest(g["point"]); face = g["yaw"] + math.pi / 2; plus = math.cos(face - h) > 0; sig += 1; kind, value = _SIGN[g["type"]]; r["signals"].append(f'<signal s="{F(s)}" t="{F(t)}" id="{sig}" name="{g["type"]}" dynamic="no" orientation="{"+" if plus else "-"}" zOffset="2" country="DE" type="{kind}" subtype="-1" value="{value}" height="0.7" width="0.7" hOffset="{F(math.remainder(face - h - (0 if plus else math.pi), 2 * math.pi))}"/>')
    for i, c in enumerate(net.crossings):
        r = next((where[k][0] for k in c["lanes"] if k in where and where[k][0]["junction"] is None), None)
        if r is None: continue
        o = [st(r, p)[:2] for p in c["outline"]]; mid = np.mean(np.asarray(c["outline"], float)[:, :2], 0); s, t, h = st(r, mid); R = np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]]); near = (np.asarray(c["outline"], float)[:, :2] - mid) @ R      # corners by metres from the middle: more tools read these than corners along the road
        if np.ptp([q[0] for q in o]) < .5: continue                                             # beyond the end of the road
        r["objects"].append(f'<object id="{i}" type="crosswalk" name="crosswalk {i}" s="{F(s)}" t="{F(t)}" zOffset="0" orientation="none" hdg="0" length="{F(np.ptp([q[0] for q in o]))}" width="{F(np.ptp([q[1] for q in o]))}"><outlines><outline id="0" closed="true">' + "".join(f'<cornerLocal id="{j}" u="{F(a)}" v="{F(b)}" z="0" height="0"/>' for j, (a, b) in enumerate(near)) + "</outline></outlines></object>")
    def marks(k, left, r):
        """Lane marks of one border, with where they begin and end along the road."""
        out, end = [], 0.
        for q in net.side(k, left):
            a, b = st(r, q["points"][0])[0], st(r, q["points"][-1])[0]; back = a > b; a, b = sorted((a, b)); style = q["style"]
            if back: style = {"solid_dashed": "dashed_solid", "dashed_solid": "solid_dashed"}.get(style, style)
            if where[k][1] > 0: style = {"solid_dashed": "dashed_solid", "dashed_solid": "solid_dashed"}.get(style, style)
            if a > end + .5: out.append((end, None))
            elif out: a = end
            else: a = 0.
            out.append((a, dict(q, style=style))); end = b
        if not out or end < r["len"] - .5: out.append((end if out else 0., None))
        text = ""
        for s, q in out:
            if q is None: text += f'<roadMark sOffset="{F(s)}" type="none" material="standard" color="standard" width="0" laneChange="both"/>'; continue
            d, g = q["dash"]; change = {"dashed": "both", "double_dashed": "both", "dots": "both"}.get(q["style"]) or {"dashed_solid": "decrease", "solid_dashed": "increase"}.get(q["style"], "none"); change = {"increase": "decrease", "decrease": "increase"}.get(change, change) if left is False and where[k][1] > 0 else change; inner = f'<type name="{_MARK[q["style"]]}" width="{F(q["width"])}"><line length="{F(d)}" space="{F(g)}" tOffset="0" sOffset="{F(g / 2)}" width="{F(q["width"])}"/></type>' if q["style"] == "dashed" else ""; text += f'<roadMark sOffset="{F(s)}" type="{_MARK[q["style"]]}" weight="standard" color="{q["color"]}" material="standard" width="{F(q["width"])}" laneChange="{change}">{inner}</roadMark>'
        return text
    def link(k, forward):
        """What comes after (or before) a lane, as road, lane and which end of that road."""
        v = L[k]["next"] if forward else L[k]["prev"]; return [(where[n][0], where[n][1], "start" if (where[n][1] < 0) == forward else "end") for n in v if n in where]
    def climbs(v):
        """The pieces of the height that say something new: where the one before goes on within half a millimetre there is none."""
        out = [v[0]]
        for g in v[1:]:
            q = np.linspace(0, g[4], 9); rise = lambda g, x: g[6][0] + x * (g[6][1] + x * (g[6][2] + x * g[6][3]))
            if np.abs(rise(out[-1], q + g[0] - out[-1][0]) - rise(g, q)).max() > 5e-4: out.append(g)
        return out
    text = []; lon = Plane(origin or m.place or ORIGIN)
    for r in roads:
        right, left = r["rows"]; out = [f'<road name="" length="{F(r["len"])}" id="{r["id"]}" junction="{-1 if r["junction"] is None else r["junction"] + 1}" rule="RHT">']; ends = []
        for tag, fore in (("predecessor", False), ("successor", True)):
            v = [q for k in right for q in link(k, fore)] + [q for k in left for q in link(k, not fore)]
            if not v: continue
            j = {q[0]["junction"] for q in v} - {None}
            if r["junction"] is None and j: ends.append(f'<{tag} elementType="junction" elementId="{min(j) + 1}"/>')
            elif len({(q[0]["id"], q[2]) for q in v}) == 1: ends.append(f'<{tag} elementType="road" elementId="{v[0][0]["id"]}" contactPoint="{v[0][2]}"/>')
        out.append("<link>" + "".join(ends) + "</link>"); top = max([L[k]["speed_limit"] or 0 for k in right + left], default=0); out.append('<type s="0" type="town">' + (f'<speed max="{F(top)}" unit="m/s"/>' if top else "") + "</type><planView>")
        for s, x, y, h, l, poly, _ in [(*r["geo"][0][:4], r["len"], None, 0)] if r["geo"][0][5] is None else r["geo"]: out.append(f'<geometry s="{F(s)}" x="{F(x)}" y="{F(y)}" hdg="{F(h)}" length="{F(l)}">' + ("<line/>" if poly is None else '<paramPoly3 pRange="normalized" ' + " ".join(f'{c}{n}="{F(v)}"' for n, q in zip("UV", poly) for c, v in zip("abcd", q)) + "/>") + "</geometry>")
        out.append("</planView><elevationProfile>" + "".join(f'<elevation s="{F(g[0])}" ' + " ".join(f'{c}="{F(v)}"' for c, v in zip("abcd", g[6])) + "/>" for g in climbs(r["geo"])) + "</elevationProfile><lateralProfile/><lanes><laneSection s=\"0\">")
        def lane(k, i):
            k_ = [f'<{tag} id="{q[1]}"/>' for tag, fore in (("predecessor", i > 0), ("successor", i < 0)) for q in link(k, fore)[:1] if (r["junction"] is not None or q[0]["junction"] is None)]; return f'<lane id="{i}" type="driving" level="false"><link>{"".join(k_)}</link><width sOffset="0" a="{F(r["wide"][0] if r["junction"] is not None else L[k]["width"])}" b="{F((r["wide"][1] - r["wide"][0]) / r["len"] if r["junction"] is not None else 0)}" c="0" d="0"/>{marks(k, False, r)}' + (f'<speed sOffset="0" max="{F(L[k]["speed_limit"])}" unit="m/s"/>' if L[k]["speed_limit"] else "") + "</lane>"
        def walk(n, count):
            if not r.get("walk") or not r["walk"][n]: return []
            gap, w = r["walk"][n]; v = [("shoulder", gap)] if gap > .15 else []; return [f'<lane id="{(count + i) * (1 if n else -1)}" type="{kind}" level="false"><width sOffset="0" a="{F(a)}" b="0" c="0" d="0"/>' + ('<height sOffset="0" inner="0.15" outer="0.15"/>' if kind == "sidewalk" else "") + "</lane>" for i, (kind, a) in enumerate(v + [("sidewalk", w)], 1)]
        if left or walk(1, 0): out.append("<left>" + "".join(reversed([lane(k, i) for i, k in enumerate(left, 1)] + walk(1, len(left)))) + "</left>")
        out.append('<center><lane id="0" type="none" level="false">' + (marks(right[0], True, r) if right else "") + "</lane></center><right>" + "".join([lane(k, -i) for i, k in enumerate(right, 1)] + walk(0, len(right))) + "</right></laneSection></lanes>")
        out.append("<objects>" + "".join(r["objects"]) + "</objects><signals>" + "".join(sorted(r["signals"], key=lambda q: q.startswith("<signalR"))) + "</signals></road>"); text.append("\n".join(out))
    of = defaultdict(list); names = {q: i for i, q in enumerate(sorted(controllers), 1)}
    for r in roads:
        if r["junction"] is not None and not r.get("bare"): of[r["junction"]].append(r)
    for q, i in names.items(): text.append(f'<controller id="{i}" name="junction {q[0] + 1} phase {q[1]}" sequence="{q[1]}">' + "".join(f'<control signalId="{s}" type="0"/>' for s in controllers[q]) + "</controller>")
    for j, v in sorted(of.items()):
        out = [f'<junction id="{j + 1}" name="junction {j + 1}">']; n = 0; low, high = set(), set()
        for r in v:
            k = r["rows"][0][0]; (low if L[k]["rule"] in ("yield", "stop") else high).add(r["id"])
            for a, i, _ in link(k, False): out.append(f'<connection id="{n}" incomingRoad="{a["id"]}" connectingRoad="{r["id"]}" contactPoint="start"><laneLink from="{i}" to="-1"/></connection>'); n += 1
        out += [f'<priority high="{a}" low="{b}"/>' for a in sorted(high) for b in sorted(low)] if low else []; out += [f'<controller id="{i}" type="0" sequence="{q[1]}"/>' for q, i in names.items() if q[0] == j]; text.append("\n".join(out) + "\n</junction>")
    every = np.concatenate([r["ref"] for r in roads]); a, b = every.min(0), every.max(0); zone = f"+proj=utm +zone={lon.zone} +ellps=WGS84 +units=m +no_defs"
    with open(path, "w", encoding="utf8", newline="\n") as f: f.write(f'<?xml version="1.0" encoding="UTF-8"?>\n{_credit(m)}<OpenDRIVE>\n<header revMajor="1" revMinor="7" name="Streetloom" version="1" north="{F(b[1])}" south="{F(a[1])}" east="{F(b[0])}" west="{F(a[0])}"><geoReference><![CDATA[{zone}]]></geoReference><offset x="{F(lon.e)}" y="{F(lon.n)}" z="0" hdg="0"/></header>\n' + "\n".join(text) + "\n</OpenDRIVE>\n")
    return path

def write_geojson(m, path, origin=None):
    """Lanes, lines, crossings, walks, lights and signs as features in longitude and latitude."""
    plane = Plane(origin or m.place or ORIGIN); off = np.array([*m.origin, 0.]); out = []
    def put(shape, p, **k): p = np.asarray(p, float).reshape(-1, 3) - off; la, lo = plane.out(p[:, 0], p[:, 1]); c = np.stack([lo.round(9), la.round(9), p[:, 2].round(3)], 1).tolist(); out.append(dict(type="Feature", geometry=dict(type=shape, coordinates=c[0] if shape == "Point" else c if shape == "LineString" else [c + c[:1]]), properties=k))
    plain = lambda r: {k: v for k, v in r.items() if k not in ("points", "outline", "point", "s")}
    for l in m.lanes.values(): put("LineString", l["points"], layer="lane", **plain(l))
    for q in m.marks: put("LineString" if q["kind"] == "line" else "Polygon", q["points"] if q["kind"] == "line" else _ccw(q["points"]), layer="mark", **plain(q))
    for c in m.crossings: put("Polygon", _ccw(c["outline"]), layer="crossing", **plain(c))
    for w in m.walks: put("LineString", w["points"], layer="walk", **plain(w))
    for l in m.lights.values(): put("Point", l["point"], layer="light", governs=m.governs[l["id"]], **plain(l))
    for s in m.signs.values(): put("Point", s["point"], layer="sign", **plain(s))
    with open(path, "w", encoding="utf8") as f: json.dump(dict(type="FeatureCollection", **(dict(attribution=m.credit) if m.credit else {}), features=out), f)
    return path
def _ccw(p): p = np.asarray(p); return p if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) > 0 else p[::-1]

def main(argv=None):
    import argparse; a = argparse.ArgumentParser(prog="python -m streetloom.standards", description="Lanelet2 (.osm) or a saved map (.json) to OpenDRIVE (.xodr), Lanelet2, GeoJSON or .json"); a.add_argument("source"); a.add_argument("target"); a = a.parse_args(argv); m = Map.load(a.source) if a.source.endswith(".json") else read_lanelet2(a.source); m.save(a.target); print(m, "->", a.target)
if __name__ == "__main__": main()

"""OpenStreetMap to OpenDRIVE: `python -m streetloom.osm town.osm town.xodr`, `streetloom.osm.convert(...)`, or `streetloom.make(map="town.osm")`.

Reads .osm (XML) files and the JSON of the Overpass API. Uses the course of the roads, their lanes, turn lanes, one-way streets,
speed limits, pavements, parking, bridges and tunnels, roundabouts, traffic lights, stop and yield signs, crossings and turn
restrictions. What OpenStreetMap does not say is filled in: widths by kind of road, smooth bends, the shape of junctions, ramps.
Buildings are taken with their outline and height where the file has them. The land is flat apart from the ramps of bridges and tunnels.

Map data from OpenStreetMap is (c) OpenStreetMap contributors, under the Open Database License 1.0. A converted map is a database
derived from it: whoever passes it on must name the source and keep that licence. The converter writes both into the file."""
import contextlib, heapq, json, math, os, sys, tempfile
from collections import Counter, defaultdict
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr
import numpy as np

CREDIT = "Contains information from OpenStreetMap (https://www.openstreetmap.org/copyright), (c) OpenStreetMap contributors, available under the Open Database License (ODbL) 1.0. This converted map is under the same licence."
#: Kind of road: rank, lane width, speed in km/h, pavements, lanes per direction of a two-way and of a one-way road.
KINDS = dict(motorway=(9, 3.75, 120, 0, 2, 2), trunk=(8, 3.5, 90, 0, 1, 2), primary=(7, 3.5, 50, 1, 1, 1), secondary=(6, 3.5, 50, 1, 1, 1), tertiary=(5, 3.25, 50, 1, 1, 1), unclassified=(4, 3.25, 50, 1, 1, 1), residential=(3, 3.25, 50, 1, 1, 1),
             living_street=(2, 3.25, 10, 1, 1, 1), road=(3, 3.25, 50, 1, 1, 1), service=(1, 3.25, 20, 0, 1, 1), track=(.5, 2.7, 30, 0, 1, 1), motorway_link=(6.5, 3.75, 60, 0, 1, 1), trunk_link=(6.4, 3.5, 60, 0, 1, 1), primary_link=(5.5, 3.5, 50, 0, 1, 1), secondary_link=(5.4, 3.5, 50, 0, 1, 1), tertiary_link=(4.5, 3.25, 50, 0, 1, 1))
WALK, PARK, SHOULDER, CLEARANCE, SLOPE = 2.6, 2.2, 2.5, 5.7, .07
#: Metres between the outermost crossings that are drawn as one junction, unless there is no room for a road between them; and how far the corners may shrink for that.
WIDEST, LEAST = 20.0, .2
#: Surfaces without asphalt.
LOOSE = {"unpaved", "dirt", "ground", "earth", "mud", "grass", "sand", "gravel", "fine_gravel", "compacted", "pebblestone", "woodchips"}
#: Metres: how deep the road of a covered tunnel lies at least, how high a road must be to stand on piers, how deep one lies under water, how much a bridge rises over it.
COVERED, PIERS, UNDER_WATER, OVER_WATER = 5.6, 2.2, 10.6, 1.8
pi = math.pi
def wrap(a): return (a + pi) % (2 * pi) - pi
def unit(h): return np.array([math.cos(h), math.sin(h)])
def leftof(h): return np.array([-math.sin(h), math.cos(h)])
def number(v, or_=None):
    try: return float(str(v).split(";")[0].replace(",", ".").split()[0].rstrip("m"))
    except (ValueError, IndexError): return or_

# ---- the file
def load(path):
    """Nodes {id: (lat, lon, tags)}, ways [(id, node ids, tags)], relations [(members, tags)], bounds or None."""
    nodes, ways, rels, box = {}, [], [], None
    with open(path, "rb") as f: head = f.read(64).lstrip(b"\xef\xbb\xbf \t\r\n")
    if head[:1] == b"{":
        with open(path, encoding="utf-8") as f: elements = json.load(f).get("elements", [])
        for e in elements:
            t = e.get("tags", {})
            if e["type"] == "node": nodes[e["id"]] = (e["lat"], e["lon"], t)
            elif e["type"] == "way": ways.append((e["id"], e.get("nodes", []), t))
            elif e["type"] == "relation": rels.append(([(m["type"], m["ref"], m.get("role", "")) for m in e.get("members", [])], t))
    elif head[:1] == b"<":
        root = None
        for ev, e in ElementTree.iterparse(path, events=("start", "end")):
            if root is None:
                root = e
                if e.tag != "osm": raise ValueError(f"{path}: the root element is <{e.tag}>, not <osm>")
            if ev == "start" or e.tag not in ("node", "way", "relation", "bounds"): continue
            t = {k.get("k"): k.get("v") for k in e.iter("tag")}
            if e.get("action") == "delete" or e.get("visible") == "false": pass
            elif e.tag == "node" and e.get("lat"): nodes[int(e.get("id"))] = (float(e.get("lat")), float(e.get("lon")), t)
            elif e.tag == "way": ways.append((int(e.get("id")), [int(k.get("ref")) for k in e.iter("nd")], t))
            elif e.tag == "relation": rels.append(([(k.get("type"), int(k.get("ref")), k.get("role", "")) for k in e.iter("member")], t))
            elif e.tag == "bounds": box = tuple(float(e.get(k)) for k in ("minlat", "minlon", "maxlat", "maxlon"))
            root.clear()
    else: raise ValueError(f"{path} is neither OSM XML nor Overpass JSON; .osm.pbf files must be converted first, for example with osmium")
    return nodes, ways, rels, box

class Plane:
    """Metres east and north of a point, along the ellipsoid: transverse Mercator to second order, a few centimetres off at 4 km."""
    def __init__(self, lat, lon): self.lat, self.lon = lat, lon; p = math.radians(lat); w = 1 - .00669437999014 * math.sin(p) ** 2; self.n = 6378137 / math.sqrt(w); self.m = 6378137 * (1 - .00669437999014) / w ** 1.5
    def __call__(self, lat, lon):
        p, d = math.radians(lat), math.radians(lon - self.lon); w = 1 - .00669437999014 * math.sin(p) ** 2; n = 6378137 / math.sqrt(w); q = math.radians((lat + self.lat) / 2); m = 6378137 * (1 - .00669437999014) / (1 - .00669437999014 * math.sin(q) ** 2) ** 1.5
        return n * math.cos(p) * d, m * (p - math.radians(self.lat)) + n * math.sin(p) * math.cos(p) * d * d / 2

# ---- what the tags of a way say, seen along the way
def oneway(t):
    v = t.get("oneway", "")
    if v in ("yes", "true", "1"): return 1
    if v in ("-1", "reverse"): return -1
    return 1 if v not in ("no", "false", "0") and (t.get("junction") in ("roundabout", "circular") or t["highway"] in ("motorway", "motorway_link")) else 0
def limit(t, kind):
    v = t.get("maxspeed", "").split(";")[0].strip()
    if v == "none": return 130.0, False
    if v == "walk": return 7.0, False
    n = number(v.replace("mph", " ").replace("km/h", " ")); return (float(KINDS[kind][2]), False) if not n or n <= 0 else (n * 1.609344 if "mph" in v else n, True)
def sided(t, key, side):
    """The value of `key` for one side: key:left, key:both, then key itself."""
    return t.get(f"{key}:{side}", t.get(f"{key}:both", t.get(key)))
class Side:
    """One side of a road, from the middle outwards, for traffic that keeps to it."""
    def __init__(self, n, w, extra, park, walk, turn): self.n, self.w, self.extra, self.park, self.walk, self.turn = n, w, extra, park, walk, turn
    @property
    def wide(self): return self.n * self.w + self.extra
    @property
    def mouth(self): return self.n * self.w + (0.0 if self.park else self.extra)      # at a junction, where nobody parks
    def lefts(self): return sum(1 for q in self.turn if q and q <= {"left", "slight_left", "sharp_left", "reverse"}) if self.turn else 0
    def key(self): return self.n, self.w, self.extra, self.park, self.walk, tuple(map(frozenset, self.turn)) if self.turn else None
class Profile:
    """Cross-section of a stretch of road: `right` has the traffic along it, `left` the traffic against it."""
    def __init__(self, t, forward, left_hand):
        k = self.kind = t["highway"]; rank, w, _, walk, two, one = KINDS[k]; o = oneway(t) * (1 if forward else -1); self.oneway, self.rank = o, rank; self.speed, self.signed = limit(t, k); self.name = t.get("name") or t.get("ref") or ""
        self.ring = t.get("junction") in ("roundabout", "circular"); total = number(t.get("lanes")); total = int(total) if total and 1 <= total <= 12 else None; ends = ("forward", "backward") if forward else ("backward", "forward")
        def count(d): v = number(t.get(f"lanes:{d}")); return int(v) if v and 1 <= v <= 8 else None
        if o: n = [0, 0]; n[o < 0] = total or one
        else:
            a, b = count("forward"), count("backward"); total = max(total or 2 * two, 2)
            if a is None and b is None: a, b = total - total // 2, total // 2
            elif a is None: a = max(total - b, 1)
            elif b is None: b = max(total - a, 1)
            n = [a, b] if forward else [b, a]
        lanes = sum(n); parks, walks = [0.0, 0.0], [False, False]; motor = k in ("motorway", "trunk") and rank >= 8
        for i in range(2):
            real = "right" if (i == 0) == forward else "left"       # i: 0 the right side along the chain, 1 the left one
            if left_hand: real = "left" if real == "right" else "right"
            v = sided(t, "parking", real); old = sided(t, "parking:lane", real)
            if v in ("lane", "street_side", "half_on_kerb") or old in ("parallel", "diagonal", "perpendicular", "marked"): parks[i] = PARK
            s = sided(t, "sidewalk", real)
            if f"sidewalk:{real}" not in t and "sidewalk:both" not in t and s in ("left", "right"): s = "yes" if s == real else "no"
            walks[i] = bool(walk) if s is None else s not in ("no", "none")
        if motor: parks = [0.0, 0.0]
        width = number(t.get("width")); w = min(max((width - sum(parks)) / lanes, 3.0), 3.75) if width and width > 4 else w
        if self.ring: w = max(w, 4.0)
        def turns(i):
            d = ends[i]; v = t.get(f"turn:lanes:{d}", t.get("turn:lanes") if o else None)
            if not v or not n[i]: return None
            q = [set(x.strip() for x in x.split(";") if x.strip() not in ("", "none")) for x in v.split("|")]; q = q[::-1] if left_hand else q
            if left_hand: q = [{x.replace("left", "?").replace("right", "left").replace("?", "right") for x in s} for s in q]
            return q if len(q) == n[i] else None
        shoulder = SHOULDER if motor else 0.0
        self.right, self.left = (Side(n[i], round(w, 3), parks[i] or (shoulder if n[i] else 0.0), parks[i] > 0, walks[i], turns(i)) for i in range(2))
        self.dirt = t["surface"] in LOOSE if "surface" in t else k == "track"; self.built = 1 if t.get("bridge", "no") != "no" else -1 if t.get("tunnel", "no") not in ("no", "building_passage", "culvert") else 0
        self.level = int(number(t.get("layer"), 1 if t.get("bridge", "no") != "no" else -1 if t.get("tunnel", "no") not in ("no", "building_passage") else 0) or 0)
    def key(self): return self.right.key(), self.left.key(), self.speed, self.kind, self.dirt
    @property
    def half(self): return (self.right.wide + self.left.wide) / 2 + (WALK if self.right.walk or self.left.walk else 0)

# ---- the course of a road: straight pieces and arcs
class Course:
    """Pieces (x, y, heading, length, curvature)."""
    def __init__(self, pieces): self.p = [q for q in pieces if q[3] > 1e-6] or pieces[:1]; self.s = np.concatenate([[0], np.cumsum([q[3] for q in self.p])]); self.len = float(self.s[-1])
    @staticmethod
    def step(q, d):
        x, y, h, _, k = q
        if abs(k * d) < 1e-9: return x + math.cos(h) * d, y + math.sin(h) * d, h
        g = h + k * d; return x + (math.sin(g) - math.sin(h)) / k, y - (math.cos(g) - math.cos(h)) / k, g
    def at(self, s): i = min(max(int(np.searchsorted(self.s, s, "right")) - 1, 0), len(self.p) - 1); return self.step(self.p[i], min(max(s, 0.0), self.len) - self.s[i])
    def cut(self, a, b):
        out = []
        for q, s0, s1 in zip(self.p, self.s, self.s[1:]):
            lo, hi = max(a, s0), min(b, s1)
            if hi - lo > 1e-6: x, y, h = self.step(q, lo - s0); out.append((x, y, h, hi - lo, q[4]))
        return Course(out)
    def points(self, step=1.0): n = max(int(math.ceil(self.len / step)), 1); s = np.linspace(0, self.len, n + 1); return s, np.array([self.at(v)[:2] for v in s])
    def near(self, p): s, q = self.points(1.0); d = np.hypot(*(q - p).T); i = int(d.argmin()); return float(s[i]), float(d[i])
def simplify(P, tol):
    keep = [0, len(P) - 1]; todo = [(0, len(P) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; L = np.hypot(*d); q = P[a + 1:b] - P[a]; e = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / L if L > 1e-6 else np.hypot(*q.T); i = int(e.argmax())
        if e[i] > tol: keep.append(a + 1 + i); todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return P[sorted(keep)]
def bend(P, least, tol=.25):
    """A smooth course along the points: each corner becomes an arc of at least `least` metres where there is room, wider as long as it stays within a metre of the corner."""
    P = np.asarray(P, float); P = P[np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > .05])]
    if len(P) < 2: return None
    P = simplify(P, tol)
    while True:
        d = np.diff(P, axis=0); L = np.hypot(*d.T); h = np.arctan2(d[:, 1], d[:, 0]); n = len(L); turn = wrap(np.diff(h)); half = np.minimum(np.abs(turn) / 2, 1.5); need = np.concatenate([[0], least * np.tan(half), [0]])
        if n == 1: break
        room = L - need[:-1] - need[1:]; j = int(room.argmin())
        if room[j] >= -1e-9: break
        if j == 0: P = np.delete(P, 1, 0)                                # too tight: fewer corners
        elif j == n - 1: P = np.delete(P, n - 1, 0)
        else: P = np.concatenate([P[:j], [(P[j] + P[j + 1]) / 2], P[j + 2:]])
    want = np.zeros(n + 1)
    for i, a in enumerate(half if n > 1 else []): want[i + 1] = max(need[i + 1], min(max(1 / max(1 / math.cos(a) - 1, 1e-9), 15), 3000) * math.tan(a))
    T = want.copy()
    for j in range(n):
        extra = want[j] - need[j] + want[j + 1] - need[j + 1]; spare = L[j] - need[j] - need[j + 1]
        if extra > spare:
            f = spare / extra
            for i in (j, j + 1): T[i] = min(T[i], need[i] + f * (want[i] - need[i]))
    out = []
    for j in range(n):
        out.append((*(P[j] + unit(h[j]) * T[j]), h[j], L[j] - T[j] - T[j + 1], 0.0))
        if j < n - 1 and abs(turn[j]) > 1e-9 and T[j + 1] > 0: r = T[j + 1] / math.tan(abs(turn[j]) / 2); out.append((*(P[j + 1] - unit(h[j]) * T[j + 1]), h[j], r * abs(turn[j]), math.copysign(1 / r, turn[j])))
    return Course(out)
def hermite(p0, h0, p1, h1):
    """One cubic from pose to pose, as an OpenDRIVE paramPoly3 piece: (x, y, heading, length, (bU, cU, dU, bV, cV, dV))."""
    d = np.asarray(p1) - p0; D = float(np.hypot(*d)); a = min(abs(wrap(h1 - h0)), 2.8); m = D * (2 * math.tan(a / 4) / math.sin(a / 2) if a > 1e-3 else 1.0); c, s = math.cos(h0), math.sin(h0); u, v = c * d[0] + s * d[1], -s * d[0] + c * d[1]; e = h1 - h0; t = (m * math.cos(e), m * math.sin(e))
    k = (m, 3 * u - 2 * m - t[0], m + t[0] - 2 * u, 0.0, 3 * v - t[1], t[1] - 2 * v); q = (np.arange(200) + .5) / 200; L = float(np.hypot(k[0] + 2 * k[1] * q + 3 * k[2] * q * q, 2 * k[4] * q + 3 * k[5] * q * q).mean()); return float(p0[0]), float(p0[1]), h0, L, k
def turn(p0, h0, p1, h1):
    """Pieces from pose to pose: straight on, one arc, straight on. Where that does not fit, one cubic."""
    a = wrap(h1 - h0); d = np.asarray(p1) - p0; k = math.sin(a)
    if .05 < abs(a) < 2.8:
        u, v = unit(h0), unit(h1); x, y = (d[0] * v[1] - d[1] * v[0]) / k, (u[0] * d[1] - u[1] * d[0]) / k; T = min(x, y)      # metres to where the two directions meet
        if T > 1: r = T / math.tan(abs(a) / 2); q = p0 + u * (x - T); e = np.asarray(p1) - v * (y - T); return Course([(*p0, h0, x - T, 0.0), (*q, h0, r * abs(a), math.copysign(1 / r, a)), (*e, h1, y - T, 0.0)]).p
    return [hermite(p0, h0, p1, h1)]
def round_ring(p0, h0, p1, h1, c, R):
    """Pieces from pose to pose round a circle, against the clock: straight on, right onto it, along it, right off it, straight on. None where that does not fit."""
    g = [math.atan2(*(p - c)[::-1]) for p in (p0, p1)]; most = (g[1] - g[0]) % (2 * pi)
    for r in (12.0, 9.0, 7.0, 5.0, 3.5):
        x, at = [], []
        for p, h, sg in ((p0, h0, 1), (p1, h1, -1)):                      # middle of the arc that touches both the line and the circle
            u = unit(h) * sg; q = p - leftof(h) * r - c; b = q @ u; d = b * b - q @ q + (R + r) ** 2
            if d < 0: break
            x.append(-b - math.sqrt(d)); e = q + u * x[-1]; at.append(math.atan2(e[1], e[0]))
        if len(at) < 2 or min(x) < 0: continue
        turn = (at[1] - at[0]) % (2 * pi); i, o = wrap(at[0] + pi / 2 - h0), wrap(h1 - at[1] - pi / 2)
        if turn > most or i > 0 or o > 0: continue
        z0, z1 = c + R * unit(at[0]), c + R * unit(at[1]); q0 = p0 + unit(h0) * x[0]
        return Course([(*p0, h0, x[0], 0.0), (*q0, h0, -i * r, -1 / r), (*z0, at[0] + pi / 2, turn * R, 1 / R), (*z1, at[1] + pi / 2, -o * r, -1 / r), (*(p1 - unit(h1) * x[1]), h1, x[1], 0.0)]).p
    return None
def around(p0, h0, p1, h1, body):
    """Pieces from pose to pose along any points, or None."""
    body = body[np.minimum(np.hypot(*(body - p0).T), np.hypot(*(body - p1).T)) > 9]
    if len(body) < 2: return None
    c = bend([p0, p0 + unit(h0) * 2, *body, p1 - unit(h1) * 2, p1], 5.0, .02); return c.p if abs(wrap(c.p[0][2] - h0)) < 1e-6 and abs(wrap(c.at(c.len)[2] - h1)) < 1e-6 else None
def trace(g, n=40): x, y, h, _, k = g; q = np.linspace(0, 1, n + 1); u, v = k[0] * q + k[1] * q ** 2 + k[2] * q ** 3, k[4] * q ** 2 + k[5] * q ** 3; c, s = math.cos(h), math.sin(h); return np.stack([x + c * u - s * v, y + s * u + c * v], 1)

# ---- the network
class Edge:
    """A road between two junctions or ends. `ways`: (way id, along the way, tags) of each stretch; `spans`: (from, to, Profile)."""
    def __init__(self, nodes, ways): self.nodes, self.ways, self.cut, self.inner, self.marks = nodes, ways, [0.0, 0.0], False, []
    def end(self, e): return self.nodes[-1 if e else 0]
class Arm:
    """One end of a road at a junction, seen by who drives in. `ahead`: heading into the junction; `offset`: middle line of the road, to the left of its course as seen that way."""
    def __init__(self, edge, end):
        self.edge, self.end = edge, end; s = edge.len - edge.cut[1] if end else edge.cut[0]; x, y, h = edge.course.at(s); self.p = np.array([x, y]); self.ahead = h if end else h + pi; q = edge.spans[-1 if end else 0][2]; self.q = q; self.into, self.out = (q.right, q.left) if end else (q.left, q.right)
        self.offset = (self.into.mouth - self.out.mouth) / 2; self.half = (self.into.mouth + self.out.mouth) / 2; self.links = []
    def lane_in(self, i): return self.p + leftof(self.ahead) * (self.offset - (i + .5) * self.into.w)
    def lane_out(self, i): return self.p + leftof(self.ahead) * (self.offset + (i + .5) * self.out.w)
    def id_in(self, i): return -(i + 1) if self.end else i + 1
    def id_out(self, i): return i + 1 if self.end else -(i + 1)

def read_net(nodes, ways, plane, box, service, left_hand, note, tracks=False):
    P = {}; used = []
    for w, refs, t in ways:
        k = t.get("highway")
        if k not in KINDS or t.get("area") == "yes" or t.get("access") in ("no", "private") or t.get("motor_vehicle") in ("no", "private") or t.get("motorcar") in ("no", "private"): continue
        if k == "track" and not tracks: continue
        if k == "service" and (not service or t.get("service") in ("parking_aisle", "driveway", "drive-through", "emergency_access")): continue
        known = [n for n in refs if n in nodes]
        if len(known) < len(refs): note["way points that are missing from the file"] += len(refs) - len(known)
        for n in known:
            if n not in P: x, y = plane(*nodes[n][:2]); P[n] = np.array([x, -y if left_hand else y])
        run = []; inside = lambda n: box is None or box[0] <= nodes[n][0] <= box[2] and box[1] <= nodes[n][1] <= box[3]
        for i, n in enumerate(known):                                      # keep what lies in the box, and the first point beyond it
            if inside(n) or i and inside(known[i - 1]) or i + 1 < len(known) and inside(known[i + 1]): run.append(n)
            if run and (run[-1] != n or i == len(known) - 1 or not inside(n) and len(run) > 1):
                run = [a for j, a in enumerate(run) if j == 0 or a != run[j - 1]]
                if len(run) > 1: used.append((w, run, t))
                run = [n] if run[-1] == n and i < len(known) - 1 and inside(known[i + 1]) else []
    while True:                                                            # chains of stretches between junctions and ends
        near = defaultdict(list)
        for w, refs, t in used:
            for i, (a, b) in enumerate(zip(refs, refs[1:])): near[a].append((b, w, i, True, t)); near[b].append((a, w, i, False, t))
        done = set(); edges = []
        def follow(n, first):
            path, along = [n], []; cur = first
            while True:
                b, w, i, f, t = cur; done.add((w, i, path[-1] if f else b)); path.append(b); along.append((w, f, t)); rest = [q for q in near[b] if (q[1], q[2], b if q[3] else q[0]) not in done]
                if len(near[b]) != 2 or not rest or b == n: return Edge(path, along)
                cur = rest[0]
        for only in (True, False):
            for n in list(near):
                if only and len(near[n]) == 2: continue
                for q in near[n]:
                    if (q[1], q[2], n if q[3] else q[0]) not in done: edges.append(follow(n, q))
        def stub(e): return min(len(near[e.end(0)]), len(near[e.end(1)])) == 1 and max(len(near[e.end(0)]), len(near[e.end(1)])) > 2 and sum(np.hypot(*(P[a] - P[b])) for a, b in zip(e.nodes, e.nodes[1:])) < 20
        def island(e): return len(near[e.end(0)]) == len(near[e.end(1)]) == 1 and sum(np.hypot(*(P[a] - P[b])) for a, b in zip(e.nodes, e.nodes[1:])) < 60
        gone = {(w, a, b) for e in edges if stub(e) or island(e) for (w, _, _), a, b in zip(e.ways, e.nodes, e.nodes[1:])}
        if not gone: return P, edges, {n for n in near if len(near[n]) > 2}
        note["dead ends under 20 m and lone roads under 60 m, left out"] += sum(stub(e) or island(e) for e in edges); new = []
        for w, refs, t in used:
            run = [refs[0]]
            for a, b in zip(refs, refs[1:]):
                if (w, a, b) in gone or (w, b, a) in gone:
                    if len(run) > 1: new.append((w, run, t))
                    run = [b]
                else: run.append(b)
            if len(run) > 1: new.append((w, run, t))
        used = new

def shape(e, P, left_hand, note):
    """Course and cross-sections of an edge."""
    pro = [Profile(t, f, left_hand) for _, f, t in e.ways]; Q = np.array([P[n] for n in e.nodes]); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]); least = max(q.half for q in pro) + 1.5
    e.course = bend(Q, least) or Course([(*Q[0], 0.0, .1, 0.0)]); e.len = e.course.len; far = max(e.course.near(q)[1] for q in Q)
    if far > 5: note["roads drawn more than 5 m off, because their bends are too tight for their width"] += 1
    at = lambda i: 0.0 if i == 0 else e.len if i == len(Q) - 1 else e.course.near(Q[i])[0]; spans = []
    for i, q in enumerate(pro):
        if spans and spans[-1][2].key() == q.key(): spans[-1][1] = i + 1
        else: spans.append([i, i + 1, q])
    out = []
    for a, b, q in spans:
        a, b = at(a), at(b)
        if out and b - out[-1][0] > 0 and (b - a < 20 or out[-1][1] - out[-1][0] < 20) and len(spans) > 1:       # too short for a taper: the longer stretch wins
            if b - a > out[-1][1] - out[-1][0]: out[-1][2] = q
            out[-1][1] = b
        else: out.append([a, b, q])
    e.spans = out; e.spans[0][0], e.spans[-1][1] = 0.0, e.len; e.level = [(at(i), at(i + 1), q.level) for i, q in enumerate(pro)]; e.built = [(at(i), at(i + 1), q.built) for i, q in enumerate(pro)]

class Grid:
    """Points of roads by 16 m cell."""
    def __init__(self): self.c = defaultdict(list)
    def add(self, p, what): self.c[int(p[0] // 16), int(p[1] // 16)].append((p, what))
    def near(self, p, r):
        k = int(r // 16) + 1; a, b = int(p[0] // 16), int(p[1] // 16)
        for y in range(b - k, b + k + 1):
            for x in range(a - k, a + k + 1):
                for q, w in self.c.get((x, y), ()):
                    if math.hypot(q[0] - p[0], q[1] - p[1]) <= r: yield q, w

def layer(e, s): return next((l for a, b, l in e.level if a <= s <= b), 0)
def squeeze(edges, note):
    """Roads drawn side by side, closer than their lanes are wide: narrower lanes, down to 2.8 m, and no shoulders or parking there."""
    g = Grid(); at = []; full = lambda q: (q.left.wide + q.right.wide) / 2; tight = {}
    for e in edges:
        for a, b, q in e.spans:
            for s in np.arange(a + 1, b, 6.0): x, y, h = e.course.at(s); at.append((e, q, s, x, y, h)); g.add((x, y), len(at) - 1)
    for i, (e, q, s, x, y, h) in enumerate(at):
        for _, k in g.near((x, y), 30):
            f, r, z, u, v, o = at[k]
            if k <= i or f is e or abs(math.cos(h - o)) < .8 or layer(e, s) != layer(f, z) or abs((u - x) * math.cos(h) + (v - y) * math.sin(h)) > 4: continue
            if any(e.end(a) == f.end(b) and (e.len - s if a else s) < 45 and (f.len - z if b else z) < 45 for a in (0, 1) for b in (0, 1)): continue
            d = abs((v - y) * math.cos(h) - (u - x) * math.sin(h)); w = full(q) + full(r) + .3
            if d < w:
                for c in (q, r): tight[c] = min(tight.get(c, 1.0), d / w)
    for q, f in tight.items():
        want = 2 * full(q) * f; n = q.left.n + q.right.n
        for sd in (q.left, q.right): sd.extra, sd.park = 0.0, False
        for sd in (q.left, q.right): sd.w = round(min(sd.w, max(want / n, 2.8)), 3)
        if want / n < 2.7: note["stretches of road that overlap one beside them"] += 1

def pavements(edges):
    """No pavement between the two carriageways of one road, nor where another road runs."""
    g = Grid(); at = {}
    for e in edges:
        at[e] = [(s, *e.course.at(s)) for s in np.linspace(0, e.len, max(int(e.len / 6), 2) + 1)]
        for a, b, q in e.spans:
            for s, x, y, h in at[e]:
                if a <= s <= b: g.add((x, y), (e, h, q, s))
    for e in edges:
        for a, b, q in e.spans:
            pts = [p for p in at[e] if a <= p[0] <= b and 15 < p[0] < e.len - 15] or [p for p in at[e] if a <= p[0] <= b]
            for side, sg in ((q.left, 1), (q.right, -1)):
                hit = 0
                for s, x, y, h in pts:
                    n = leftof(h) * sg; half = (q.left.wide + q.right.wide) / 2; bad = False
                    for o, (f, k, r, z) in g.near((x, y), 34):
                        if f is e and abs(z - s) < 60: continue
                        d = (np.array(o) - (x, y)) @ n; along = abs((np.array(o) - (x, y)) @ unit(h))
                        if along > 6 or d <= 0: continue
                        twin = q.oneway and r.oneway and math.cos(k - h) * q.oneway * r.oneway < -.9 and (sg > 0) == (q.oneway > 0); width = (r.left.wide + r.right.wide) / 2
                        if twin and d < 34 or abs(math.cos(k - h)) > .8 and d < half + width + WALK + .3: bad = True
                    hit += bad
                if q.ring and sg * q.oneway > 0: hit = len(pts)            # the island in a roundabout
                if hit > .3 * len(pts):
                    side.walk = False
                    if side.park and side.n == 0: side.park, side.extra = False, 0.0

def cuts(cluster, arms, inner):
    """How far each arm must end before the middle of the junction, so that no other arm reaches over its end."""
    pts = {}
    for e, end in arms: s, p = e.course.points(1.0); s = s if end == 0 else e.len - s; k = s <= 90; pts[e, end] = (p[k], e.spans[-1 if end else 0][2])
    for e in inner: pts[e, None] = (e.course.points(1.0)[1], e.spans[0][2])
    out = {}
    for e, end in arms:
        q = e.spans[-1 if end else 0][2]; cap = min(45.0, e.len); others = [(p, r.half + (4.5 if r.right.walk or r.left.walk or q.right.walk or q.left.walk else .5)) for k, (p, r) in pts.items() if k != (e, end)]; s = 5.0
        while s < cap:
            x, y, h = e.course.at(e.len - s if end else s); n = leftof(h) * q.half; c = np.array([x, y]); probe = np.stack([c - n, c, c + n])
            if all(np.hypot(p[:, None, 0] - probe[None, :, 0], p[:, None, 1] - probe[None, :, 1]).min() > w for p, w in others): break
            s += 1.0
        out[e, end] = min(s, cap)
    return out

def cluster(edges, keys, note):
    """Junctions: single points, or several that lie too close together for a road in between."""
    parent = {n: n for n in keys}
    def find(n):
        while parent[n] != n: parent[n] = parent[parent[n]]; n = parent[n]
        return n
    dirty = set(keys); size = {}; spot = {n: [] for n in keys}
    for e in edges:
        for i in (0, 1):
            if e.end(i) in keys: spot[e.end(i)] = [e.course.at(0.0 if i == 0 else e.len)[:2]]
    def span(a, b): p = np.array(spot[a] + spot[b]); return math.hypot(*(p.max(0) - p.min(0)))
    while dirty:
        arms, inner = defaultdict(list), defaultdict(list)
        for e in edges:
            ends = [find(e.end(i)) if e.end(i) in parent else None for i in (0, 1)]
            if e.inner: inner[ends[0] or ends[1]].append(e); continue
            for i in (0, 1):
                if ends[i] is not None: arms[ends[i]].append((e, i))
        for c in {find(n) for n in dirty}: size.update(cuts(c, arms[c], inner[c]))
        dirty = set()
        for e in edges:
            if e.inner: continue
            on = [e.end(i) in parent for i in (0, 1)]; a, b = (size[e, i] if on[i] else 0.0 for i in (0, 1))
            if a + b <= e.len - 8: e.cut = [a, b]; continue
            if all(on) and not e.spans[0][2].ring and e.len >= 14 and find(e.end(0)) != find(e.end(1)) and span(find(e.end(0)), find(e.end(1))) > WIDEST and (e.len - 6) / (a + b) > LEAST: f = (e.len - 6) / (a + b); e.cut = [a * f, b * f]; continue      # one junction would be too wide: keep a short road, with tighter corners
            if all(on) and (e.len < 45 or e.spans[0][2].ring and e.len < 60): e.inner = True; x, y = find(e.end(0)), find(e.end(1)); spot[x] = spot[x] + spot[y] if x != y else spot[x]; parent[y] = x; dirty.add(x)
            elif e.len >= 16: f = (e.len - 8) / (a + b); e.cut = [a * f, b * f]
            else: e.inner = True; e.dropped = True; note["dead ends too short to drive on, left out"] += 1; dirty |= {find(e.end(i)) for i in (0, 1) if on[i]}
    group = defaultdict(set)
    for n in keys: group[find(n)].add(n)
    return dict(group), find

def turns(n, opts, tokens):
    """Which of `n` lanes, counted from the middle, lead where. `opts`: (angle, lanes there), from left to right."""
    use = [[] for _ in opts]; ahead = [k for k, (a, _) in enumerate(opts) if abs(a) < .7]; main = min(ahead, key=lambda k: abs(opts[k][0]) - .1 * opts[k][1]) if ahead else None
    if tokens and any(tokens):
        for i, tok in enumerate(tokens):
            for k, (a, _) in enumerate(opts):
                name = {"through"} if abs(a) < .35 else set()
                if a > .2 or main is not None and k < main: name |= {"left", "slight_left", "sharp_left"}
                if a < -.2 or main is not None and k > main: name |= {"right", "slight_right", "sharp_right"}
                if k == main: name |= {"through"} | ({"slight_left"} if a > .1 else {"slight_right"} if a < -.1 else set())
                if (not tok or any(q.startswith("merge") for q in tok)) and (k == main or main is None) or tok & name: use[k].append(i)
    if main is not None and not use[main]:
        drop = max(n - opts[main][1], 0); lo, hi = 0, n; slight = lambda ks: any(abs(opts[k][0]) < .7 for k in ks); L, R = range(main), range(main + 1, len(opts))
        if drop and slight(R): hi -= drop
        elif drop and (slight(L) or len(L)): lo += drop
        elif drop and len(R): hi -= drop
        use[main] = list(range(lo, max(hi, lo + 1)))
        for k in (main - 1, main + 1):                                    # a fork: the lanes that do not go on
            if 0 <= k < len(opts) and not use[k] and abs(opts[k][0]) < .7: use[k] = list(range(lo))[:opts[k][1]] or [0] if k < main else list(range(hi, n))[-opts[k][1]:] or [n - 1]
    for k in range(len(opts)):
        if not use[k]: use[k] = [0] if (k < main if main is not None else opts[k][0] > 0) else [n - 1]
    for i in range(n):
        if not any(i in u for u in use): k = main if main is not None else 0 if i < n / 2 else len(opts) - 1; use[k] = sorted(use[k] + [i])
    return use

class Junction:
    def __init__(self, id, nodes, arms, inner):
        self.id, self.nodes, self.arms, self.inner, self.roads, self.lights, self.h = id, nodes, arms, inner, [], False, 0.0; self.ring = any(e.spans[0][2].ring for e in inner); self.circle = None; q = [e for e in inner if e.spans[0][2].ring]
        if q and Counter(n for e in q for n in {e.end(0), e.end(1)}).most_common()[-1][1] == 2 or len(q) == 1 and q[0].end(0) == q[0].end(1):      # all of it lies in here
            p = np.concatenate([e.course.points(2.0)[1] for e in q]); c = (p.max(0) + p.min(0)) / 2; d = np.hypot(*(p - c).T); w = max(e.spans[0][2].left.mouth + e.spans[0][2].right.mouth for e in q) / 2
            if d.min() - w > 2 and d.min() > .6 * d.max(): self.circle = c, float(d.min() - w), float(d.max() + w)

def routes(j, a, bans):
    """Arms that can be reached from arm `a`, each with the inner roads on the way."""
    out = {}; start = (a.edge, a.end); todo = [(start, [])]; seen = {start}; at = defaultdict(list)
    for b in j.arms: at[b.edge.end(b.end)].append((b.edge, b.end, b))
    for e in j.inner:
        if not getattr(e, "dropped", False):
            for i in (0, 1): at[e.end(i)].append((e, i, None))
    while todo:
        (e, end), path = todo.pop(0); n = e.end(end); way = e.ways[-1 if end else 0][0]; no, only = bans.get((way, n), (set(), set()))
        for f, i, b in at[n]:                                             # leave by the end `i` of f
            q = f.spans[0 if i == 0 else -1][2]; to = f.ways[0 if i == 0 else -1][0]
            if f is e and i == end or not (q.right.n if i == 0 else q.left.n) or to in no or only and to not in only: continue
            if b is not None: out.setdefault(b, path); continue
            k = (f, 1 - i)
            if k not in seen: seen.add(k); todo.append((k, path + [(f, i)]))
    return out

def connect(j, bans):
    """Lanes through a junction: (arm, lane, arm, lane, geometry, width there, width here)."""
    ways = {a: routes(j, a, bans) for a in j.arms if a.into.n}; angle = lambda a, b: wrap(b.ahead + pi - a.ahead); merge = defaultdict(list)
    for a, r in ways.items():
        for b in list(r):
            ringed = sum(e.len for e, _ in r[b] if e.spans[0][2].ring)
            if b is a and ringed < 25 or abs(angle(a, b)) > 2.5 and ringed < 15: del r[b]
        for b in r:
            if abs(angle(a, b)) < .7: merge[b].append(a)
    for a, r in ways.items():
        opts = sorted(r, key=lambda b: -(angle(a, b) if abs(angle(a, b)) < 2.9 else -3.0))
        if not opts: continue
        for b, lanes in zip(opts, turns(a.into.n, [(angle(a, b), b.out.n) for b in opts], a.into.turn)):
            m, n = b.out.n, len(lanes); t = angle(a, b); main = min(merge[b], key=lambda c: abs(angle(c, b)) - .1 * c.into.n) if merge[b] else None; off = 0
            if abs(t) >= .7: outer = t < 0
            elif a is not main: outer = t > 0
            else: outer = False; side = [c for c in merge[b] if c is not a and angle(c, b) < angle(a, b)]; off = side[0].into.n if len(side) == 1 and side[0].into.n + n == m else 0
            for k, i in enumerate(lanes):
                o = max(m - n + k, 0) if outer else min(k + off, m - 1); p0, p1 = a.lane_in(i), b.lane_out(o); h0, h1 = a.ahead, b.ahead + pi; ring = [(e, i) for e, i in r[b] if e.spans[0][2].ring]; geo = None
                if ring and j.circle: geo = round_ring(p0, h0, p1, h1, j.circle[0], sum(j.circle[1:]) / 2)
                if ring and not geo: geo = around(p0, h0, p1, h1, np.concatenate([e.course.points(2.0)[1][::1 if i == 0 else -1] for e, i in ring]))
                geo = geo or turn(p0, h0, p1, h1); last = i == a.into.n - 1 and o == m - 1 and b is opts[-1] and abs(t) < .7 and all(c is a or angle(c, b) <= t for c in merge[b])
                hard = tuple(0.0 if x.park else x.extra for x in (a.into, b.out)) if last else (0.0, 0.0); j.roads.append((a, i, b, o, geo, a.into.w, b.out.w, hard))

# ---- heights: roads that cross without meeting
def heights(edges, junctions, find, note, water=()):
    """Lifts bridges and lowers tunnels where they cross another road, with ramps of 7 %. Gives {edge: function of s}."""
    at = {n: j for j in junctions for n in j.nodes}; g = Grid(); segs = []
    def add(owner, q, s): segs.extend((owner, q[i], q[i + 1], s[i], s[i + 1]) for i in range(len(q) - 1))
    for e in edges: c = e.course.cut(e.cut[0], e.len - e.cut[1]); s, q = c.points(4.0); add(e, q, s + e.cut[0])
    for j in junctions:
        for r in j.roads: q = trace(r[4][0], 8) if isinstance(r[4][0][4], tuple) else Course(r[4]).points(4.0)[1]; add(j, q, np.zeros(len(q)))
    for i, (_, a, b, _, _) in enumerate(segs): g.add((a + b) / 2, i)
    for j in junctions:                                                    # a junction inside a tunnel or on a bridge: all its arms are
        q = [layer(a.edge, a.edge.len - a.edge.cut[1] if a.end else a.edge.cut[0]) for a in j.arms]; j.level = min(q) if min(q) > 0 else max(q) if max(q) < 0 else 0
    level = lambda o, s: o.level if isinstance(o, Junction) else layer(o, s); wide = lambda o: 8.0 if isinstance(o, Junction) else max(q.half for _, _, q in o.spans); last = {}; cross = []; flat = Counter()
    for i, (o, a, b, s0, s1) in enumerate(segs):
        for p, k in g.near((a + b) / 2, 26):
            if k <= i: continue
            q, c, d, z0, z1 = segs[k]
            if q is o or isinstance(q, Junction) and isinstance(o, Edge) and q in (at.get(o.end(0)), at.get(o.end(1))) or isinstance(o, Junction) and isinstance(q, Edge) and o in (at.get(q.end(0)), at.get(q.end(1))): continue
            m, n = level(o, s0), level(q, z0)
            if m != n:                                                     # one over the other, across or along; every 8 m will do
                if math.hypot(*(p - (a + b) / 2)) > min(wide(o) + wide(q), 26): continue
                s, z = (s0 + s1) / 2, (z0 + z1) / 2; key = (id(o), id(q), int(s // 8), int(z // 8))
                if key not in last: last[key] = True; cross.append((o, s, q, z, max(m, n) > 0) if m > n else (q, z, o, s, max(m, n) > 0))
                continue
            u, v, w = b - a, d - c, c - a; D = u[0] * v[1] - u[1] * v[0]
            if abs(D) < 1e-9: continue
            x, y = (w[0] * v[1] - w[1] * v[0]) / D, (w[0] * u[1] - w[1] * u[0]) / D
            if not (0 <= x <= 1 and 0 <= y <= 1): continue
            flat[frozenset((id(o), id(q)))] += 1
    if flat: note["pairs of roads that cross on the same level without a junction"] += len(flat)
    wet = []                                                               # (road, middle, height or depth, half the length, whether it rises) over and under water
    for e in edges:
        if not water or not any(l for _, _, l in e.level): continue
        s, q = e.course.points(4.0); inside = np.zeros(len(s), bool)
        for rings in water: inside |= within(rings, q)
        i = 0
        while i < len(s):
            k = i
            while k < len(s) and inside[k] == inside[i]: k += 1
            if inside[i]:
                a, b = s[max(i - 1, 0)], s[min(k, len(s) - 1)]; l = layer(e, (a + b) / 2)
                if l: wet.append((e, (a + b) / 2, OVER_WATER if l > 0 else UNDER_WATER, (b - a) / 2 + (0 if l > 0 else 6), l > 0))
            i = k
    if not cross and not wet: return {e: None for e in edges}
    need = [0.0] * len(cross); near = defaultdict(list)
    for e in edges:
        a, b = at.get(e.end(0)), at.get(e.end(1)); e.span = e.len - sum(e.cut)
        if a and b: near[a].append((b, e.span)); near[b].append((a, e.span))
    fixed = defaultdict(list); A = {j: math.inf for j in junctions}        # what lies on the ground beside or below a crossing stays there: metres to the nearest such place
    for hi, s, lo, z, up in cross:
        o, x = (lo, z) if up else (hi, s)
        if level(o, x): continue
        if isinstance(o, Junction): A[o] = 0.0; continue
        fixed[o].append(x)
        for i, d in ((0, x - o.cut[0]), (1, o.len - o.cut[1] - x)):
            if at.get(o.end(i)): A[at[o.end(i)]] = min(A[at[o.end(i)]], max(d, 0))
    todo = [(d, id(j), j) for j, d in A.items() if d < math.inf]; heapq.heapify(todo)
    while todo:
        d, _, j = heapq.heappop(todo)
        if d > A[j]: continue
        for k, l in near[j]:
            if d + l < A[k]: A[k] = d + l; heapq.heappush(todo, (d + l, id(k), k))
    def free(o, s):
        """The most a road may leave the ground at `s`."""
        if isinstance(o, Junction): return SLOPE * A[o]
        return SLOPE * min([abs(s - x) for x in fixed.get(o, ())] + [A[at[o.end(i)]] + max(d, 0) for i, d in ((0, s - o.cut[0]), (1, o.len - o.cut[1] - s)) if at.get(o.end(i))] + [math.inf])
    def field(up):
        """Height above (or depth below) the plain that the crossings ask for, everywhere."""
        own = defaultdict(list); H = {j: 0.0 for j in junctions}
        for (hi, s, lo, z, lift), v in zip(cross, need):
            if lift != up or v <= 0: continue
            o, x, other = (hi, s, lo) if up else (lo, z, hi)
            if isinstance(o, Junction): H[o] = max(H[o], v)
            else:
                r = wide(other) + 14; own[o].append((x, v, r))
                for i, d in ((0, x - o.cut[0]), (1, o.len - o.cut[1] - x)):
                    if at.get(o.end(i)): H[at[o.end(i)]] = max(H[at[o.end(i)]], v - SLOPE * max(d - r, 0))
        for o, x, v, r, lift in wet:
            if lift != up: continue
            own[o].append((x, v, r))
            for i, d in ((0, x - o.cut[0]), (1, o.len - o.cut[1] - x)):
                if at.get(o.end(i)): H[at[o.end(i)]] = max(H[at[o.end(i)]], v - SLOPE * max(d - r, 0))
        todo = [(-v, id(j), j) for j, v in H.items() if v > 0]; heapq.heapify(todo)
        while todo:
            v, _, j = heapq.heappop(todo)
            if -v < H[j]: continue
            for k, d in near[j]:
                if -v - SLOPE * d > H[k] + 1e-9: H[k] = -v - SLOPE * d; heapq.heappush(todo, (-H[k], id(k), k))
        def f(o, s):
            if isinstance(o, Junction): return min(H[o], free(o, 0))
            v = 0.0
            for i, d in ((0, s - o.cut[0]), (1, o.len - o.cut[1] - s)):
                if at.get(o.end(i)): v = max(v, H[at[o.end(i)]] - SLOPE * max(d, 0))
            return min(free(o, s), max([v] + [w - SLOPE * max(abs(s - x) - r, 0) for x, w, r in own.get(o, ())]))
        return f
    for _ in range(4):                                                    # more than once for three roads over each other
        up, down = field(True), field(False); h = lambda o, s: up(o, s) - down(o, s); need = [min(max(CLEARANCE + h(lo, z) if lift else CLEARANCE - h(hi, s), 0), 3 * CLEARANCE) for hi, s, lo, z, lift in cross]
    up, down = field(True), field(False); low = {frozenset((id(a), id(b))) for a, s, b, z, _ in cross if h(a, s) - h(b, z) < CLEARANCE - 1}
    if low: note["pairs of roads with less than 4.7 m between them somewhere, because one has no room for a longer ramp"] += len(low)
    for j in junctions: j.h = h(j, 0)
    def profile(e):
        a, b = e.cut[0], e.len - e.cut[1]; ends = [at[e.end(i)].h if at.get(e.end(i)) else h(e, (a, b)[i]) for i in (0, 1)]; w = 12.0; n = max(int((b - a) / 8), 1); knots = np.linspace(a, b, n + 1); f = lambda s: ends[0] if s <= a else ends[1] if s >= b else h(e, s)
        v = np.array([np.mean([f(s + d) for d in np.linspace(-w, w, 13)]) for s in knots]); r = min(2 * w, (b - a) / 2); miss = ends[0] - v[0], ends[1] - v[-1]; ease = lambda d: (lambda q: q * q * (3 - 2 * q))(np.clip(1 - d / r, 0, 1)); v = v + miss[0] * ease(knots - a) + miss[1] * ease(b - knots)
        m = np.gradient(v, knots) if n > 1 else np.zeros(2); m[0] = m[-1] = 0.0; return None if np.abs(v).max() < 1e-6 else (knots - a, v, m)
    return {e: profile(e) for e in edges}

# ---- signs, lights, crossings
def furnish(edges, junctions, nodes, P, find, note):
    at = {n: j for j in junctions for n in j.nodes}
    for e in edges:
        e.stop, seen = [None, None], []
        for i, n in enumerate(e.nodes):
            t = nodes[n][2]; k = t.get("highway")
            if not k and "crossing" not in t or n in at: continue
            s = e.course.near(P[n])[0] - e.cut[0]; L = e.len - sum(e.cut); f = e.ways[min(i, len(e.ways) - 1)][1]
            if k in ("traffic_signals", "stop", "give_way"):
                d = t.get("traffic_signals:direction", t.get("direction")); aim = None if d not in ("forward", "backward") else int((d == "forward") == f)
                for end in (0, 1) if aim is None else (aim,):
                    gap = L - s if end else s; j = at.get(e.end(end))
                    if j is None or gap > 45 or aim is None and gap > (s if end else L - s): continue
                    if k == "traffic_signals": j.lights = True
                    elif aim is not None or gap < 30: e.stop[end] = "206" if k == "stop" else "205"
            if (k == "crossing" or "crossing" in t) and t.get("crossing") not in ("no", "unmarked", "informal") and t.get("crossing:markings") != "no": seen.append(s)
        e.zebra = seen
    for j in junctions:
        tags = [nodes[n][2].get("highway") for n in j.nodes] + [nodes[n][2].get("highway") for e in j.inner for n in e.nodes]; j.lights |= "traffic_signals" in tags; into = [a for a in j.arms if a.into.n]; j.lights &= len(into) > 1
        top = max((a.q.rank + 20 * a.q.ring for a in into), default=0); same = all(a.q.rank == top for a in into); signed = any(a.edge.stop[a.end] for a in into)
        for a in j.arms:
            a.sign = a.edge.stop[a.end] if a.into.n and not j.lights else None
            if a.sign or not a.into.n or j.lights or j.ring or "stop" in tags and len(into) < 3: continue
            straight = any(b is not a and b.out.n and abs(wrap(b.ahead + pi - a.ahead)) < .7 for b in j.arms)
            if a.q.rank + 20 * a.q.ring < top or same and not signed and len(into) == 3 and len(j.arms) == 3 and not straight: a.sign = "205"
            if "stop" in tags and "give_way" not in tags: a.sign = "206"
        for a in j.arms: a.zebra = a.q.right.walk and a.q.left.walk and (j.lights or any((a.edge.len - sum(a.edge.cut) - s if a.end else s) < 14 for s in a.edge.zebra) or a.edge.end(a.end) in j.nodes and any(nodes[n][2].get("crossing") for n in j.nodes))

# ---- OpenDRIVE
def F(v): return v if isinstance(v, str) else str(int(v)) if isinstance(v, (int, np.integer)) else repr(round(float(v), 10) + 0.0)
def tag(n, body=None, **a): s = "<" + n + "".join(f" {k}={quoteattr(F(v))}" for k, v in a.items()); return s + "/>" if not body else s + ">\n" + "\n".join(body) + f"\n</{n}>"
def ease(a, b, L): return a, 0.0, 3 * (b - a) / L ** 2, 2 * (a - b) / L ** 3
def rec(n, k, rows): return [tag(n, **{k: s}, a=a, b=b, c=c, d=d) for s, (a, b, c, d) in rows]
def geometry(pieces, m):
    out, s = [], 0.0
    for x, y, h, L, k in pieces:
        if isinstance(k, tuple): g = tag("paramPoly3", pRange="normalized", aU=0, bU=k[0], cU=k[1], dU=k[2], aV=0, bV=m * k[3], cV=m * k[4], dV=m * k[5])
        else: g = tag("arc", curvature=m * k) if abs(k) > 1e-9 else tag("line")
        out.append(tag("geometry", [g], s=s, x=x, y=m * y, hdg=wrap(m * h), length=L)); s += L
    return tag("planView", out), s
def within(rings, q):
    """Which of the points lie inside the rings of an area, by the even-odd rule."""
    q = np.asarray(q, float); odd = np.zeros(len(q), bool)
    for r in rings:
        for a, b in zip(r, np.roll(r, -1, 0)):
            if a[1] != b[1]: odd ^= ((a[1] > q[:, 1]) != (b[1] > q[:, 1])) & (q[:, 0] < (b[0] - a[0]) * (q[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
    return odd
def clipped(ring, lo, hi):
    """A ring cut to a rectangle."""
    p = [tuple(v) for v in ring]
    for k in (0, 1):
        for lim, sg in ((lo[k], 1), (hi[k], -1)):
            out = []
            for a, b in zip(p, p[1:] + p[:1]):
                u, v = sg * (a[k] - lim), sg * (b[k] - lim)
                if u >= 0: out.append(a)
                if (u >= 0) != (v >= 0): t = u / (u - v); out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            p = out
    return np.array(p) if len(p) > 2 else None
def use(t):
    """What an area is to the map: water, field, wood, park, houses (low, with gardens), or None."""
    l, n = t.get("landuse"), t.get("natural")
    if n in ("water", "bay") or t.get("waterway") in ("riverbank", "dock") or l in ("reservoir", "basin"): return None if t.get("tunnel", "no") != "no" or t.get("intermittent") == "yes" else "water"
    if l in ("farmland", "meadow", "farmyard", "orchard", "vineyard") or n in ("grassland", "heath"): return "field"
    if l == "forest" or n in ("wood", "scrub"): return "wood"
    if l in ("grass", "recreation_ground", "village_green", "cemetery") or t.get("leisure") in ("park", "garden", "golf_course", "pitch"): return "park"
    return "houses" if l == "residential" and t.get("residential") in ("rural", "detached", "suburban", "single_family") else None
def areas(nodes, ways, rels, plane, P, left_hand, note):
    """[(use, rings)] of the land around the roads, and the courses of ferries."""
    q = np.array(list(P.values())); lo, hi = q.min(0) - 250, q.max(0) + 250; by = {w: r for w, r, _ in ways}; out, boats = [], []
    def xy(refs): v = np.array([plane(*nodes[n][:2]) for n in refs if n in nodes]).reshape(-1, 2); return v * (1, -1) if left_hand else v
    def add(kind, rings):
        rings = [r for r in (clipped(xy(r), lo, hi) for r in rings if len(r) > 3) if r is not None]
        if rings: out.append((kind, rings))
    for w, r, t in ways:
        kind = use(t)
        if kind and r[0] == r[-1]: add(kind, [r])
        if t.get("route") == "ferry":
            v = xy(r)
            if len(v) > 1 and (v > lo).all() and (v < hi).all(): boats.append(v)
    for members, t in rels:
        kind = use(t) if t.get("type") == "multipolygon" else None
        if not kind: continue
        left = [list(by[i]) for k, i, _ in members if k == "way" and i in by]; rings = []
        while left:                                                        # ways that meet end to end make a ring
            r = left.pop()
            while r[0] != r[-1]:
                k = next((k for k, o in enumerate(left) if r[-1] in (o[0], o[-1])), None)
                if k is None: break
                o = left.pop(k); r += (o if o[0] == r[-1] else o[::-1])[1:]
            if r[0] == r[-1]: rings.append(r)
            else: note["areas that the file holds only in part, left out"] += 1
        if rings: add(kind, rings)
    return out, boats
STOREY, LEAST_BUILDINGS = 3.3, 10                                          # metres; buildings per kilometre of road below which a file does not show its houses
def buildings(nodes, ways, rels, plane, P, left_hand, note):
    """[(height in metres, ring)] of the buildings within 250 m of the roads. Courtyards are not left open."""
    q = np.array(list(P.values())); lo, hi = q.min(0) - 250, q.max(0) + 250; by = {w: r for w, r, _ in ways}; out = []; guessed = 0
    rings = [(r, t) for _, r, t in ways if t.get("building", "no") != "no" and r and r[0] == r[-1]]
    rings += [(by[i], t) for members, t in rels if t.get("building", "no") != "no" for k, i, role in members if k == "way" and role != "inner" and by.get(i) and by[i][0] == by[i][-1]]
    for r, t in rings:
        v = np.array([plane(*nodes[n][:2]) for n in r[:-1] if n in nodes]).reshape(-1, 2); v = v * (1, -1) if left_hand else v
        if len(v) < 3 or (v.min(0) < lo).any() or (v.max(0) > hi).any() or t.get("location") == "underground": continue
        h = number(t.get("height")); n = number(t.get("building:levels"))
        if not h: h = n * STOREY + .6 if n else {"garage": 2.8, "garages": 2.8, "shed": 2.6, "hut": 2.8, "roof": 4., "house": 6.5, "detached": 6.5, "bungalow": 4., "industrial": 8., "warehouse": 8.}.get(t["building"], 9.); guessed += not n
        out.append((min(max(h, 2.4), 900.), v))
    if guessed: note["buildings without a height, which is guessed from their kind"] += guessed
    return out
def works(e, h):
    """[(kind, from, to)] of the stretches of a road that stand on piers or lie below the ground. `h`: its height profile."""
    a, L = e.cut[0], e.len - sum(e.cut); n = max(int(L / 2), 1); s = np.linspace(0, L, n + 1); tag_ = lambda x: next((k for u, v, k in e.built if u <= x + a <= v), 0); z = np.zeros(n + 1)
    if h:
        k = np.clip(np.searchsorted(h[0], s, "right") - 1, 0, len(h[0]) - 2); D = h[0][k + 1] - h[0][k]; t = (s - h[0][k]) / D
        z = (1 + 2 * t) * (1 - t) ** 2 * h[1][k] + t * (1 - t) ** 2 * D * h[2][k] + t * t * (3 - 2 * t) * h[1][k + 1] + t * t * (t - 1) * D * h[2][k + 1]
    flat = {i for i, (u, v, k) in enumerate(e.built) if k < 0 and (z[(s + a >= u) & (s + a <= v)] > -.4).all()}
    def kind(i):
        x = (s[i] + s[i + 1]) / 2; y = (z[i] + z[i + 1]) / 2; k = tag_(x); w = next((j for j, (u, v, _) in enumerate(e.built) if u <= x + a <= v), -1)
        if k < 0 and (y <= -COVERED or w in flat): return "tunnel"
        return "cut" if y < -.4 else "bridge" if k > 0 or y > PIERS else None
    out = []
    for i in range(n):
        k = kind(i)
        if k and out and out[-1][0] == k and out[-1][2] == s[i]: out[-1][2] = s[i + 1]
        elif k: out.append([k, s[i], s[i + 1]])
    return out
def mark(kind, color="white"): return tag("roadMark", sOffset=0, type=kind, weight="standard", color=color, width=.12, laneChange="both" if kind == "broken" else "none")

def tidy(spans, least=24.0):
    """Stretches shorter than `least` give their lanes no room to begin and end: those at the ends of a road grow, others go to a neighbour."""
    spans = [list(v) for v in spans]
    while len(spans) > 1:
        i = min(range(len(spans)), key=lambda k: spans[k][1] - spans[k][0]); D = spans[i][1] - spans[i][0]
        if D >= least: break
        if 0 < i < len(spans) - 1: spans[i - 1][1] = spans[i + 1][0] = (spans[i][0] + spans[i][1]) / 2; del spans[i]; continue
        k = 1 if i == 0 else len(spans) - 2; room = spans[k][1] - spans[k][0] + D
        if len(spans) > 2 and room < 2 * least:                            # what is left of the neighbour would be short in turn
            if i == 0: spans[0][1] = spans[1][1]
            else: spans[-1][0] = spans[k][0]
            del spans[k]; continue
        at = min(least, room / 2)
        if i == 0: spans[0][1] = spans[1][0] = spans[0][0] + at
        else: spans[-1][0] = spans[k][1] = spans[-1][1] - at
        if len(spans) == 2: break
    return spans
def sections(e, m, met):
    """Lane sections of a road. Lanes that begin or end get their width over up to 30 m; the lanes of both sides of a change are linked."""
    a, b = e.cut[0], e.len - e.cut[1]; spans = [[max(s, a) - a, min(t, b) - a, q] for s, t, q in e.spans if min(t, b) - max(s, a) > 1]; spans = spans or [[0.0, b - a, e.spans[0][2]]]; spans[0][0], spans[-1][1] = 0.0, b - a
    for x, y in zip(spans, spans[1:]): y[0] = x[1]
    spans = tidy(spans)
    def match(x, y):                                                     # lane i of x goes on as lane i + shift of y
        d = y.n - x.n; k = min(abs(d), max((y if d > 0 else x).lefts() - (x if d > 0 else y).lefts(), 0)); return k if d > 0 else -k
    def total(rows, x):                                                  # several widths as one cubic from x on
        o = np.zeros(4)
        for sign, r in rows: z, (p, q, u, v) = [k for k in r if k[0] <= x + 1e-9][-1]; d = x - z; o += sign * np.array([p + d * (q + d * (u + d * v)), q + d * (2 * u + 3 * v * d), u + 3 * v * d, v])
        return tuple(o)
    out, offs = [], []; joint = [e.end(i) in met for i in (0, 1)]
    for i, (s0, s1, q) in enumerate(spans):
        D = s1 - s0; T = min(30.0, .45 * D); body = {}; rows = []
        for si, sd in enumerate((q.right, q.left)):
            other = [None if k < 0 or k >= len(spans) else (spans[k][2].right, spans[k][2].left)[si] for k in (i - 1, i + 1)]; lanes = []
            def width(own, ends, T=T, hold=(0.0, 0.0)):
                v = [own if x is None else x for x in ends]; c = lambda x: (x, 0.0, 0.0, 0.0); h0, h1 = hold; r = [(0.0, c(v[0]))] if h0 or v[0] == own else []
                if v[0] != own: r += [(h0, ease(v[0], own, T)), (h0 + T, c(own))]
                if v[1] != own: r += [(D - h1 - T, ease(own, v[1], T))] + ([(D - h1, c(v[1]))] if h1 else [])
                return r
            for l in range(sd.n):
                link, ends = [None, None], [None, None]
                for z, o in enumerate(other):
                    if o is None: continue
                    k = l + (match(sd, o)); ok = 0 <= k < o.n; ends[z] = min(sd.w, o.w) if ok else 0.0; link[z] = k + 1 if ok else None
                lanes.append(("driving", width(sd.w, ends), link, l == sd.n - 1))
            if sd.extra:
                ends = [None if o is None else min(sd.extra, o.extra) for o in other]; at = [other[z] is None and joint[z] and sd.park for z in (0, 1)]; f = min(1.0, D / 40)
                lanes.append(("parking" if sd.park else "shoulder", width(sd.extra, [0.0 if at[z] else ends[z] for z in (0, 1)], 8.0 * f if any(at) else T, [8.0 * f if at[z] else 0.0 for z in (0, 1)]), [None, None], False))
            rows += [(.5 if si == 0 else -.5, r) for _, r, _, _ in lanes]
            if sd.walk: lanes.append(("sidewalk", width(WALK, [None, None]), [None, None], False))
            body[si] = lanes
        offs += [(s0 + x, total(rows, x)) for x in sorted({0.0} | {round(x, 9) for _, r in rows for x, _ in r})]
        both = q.left.n and q.right.n; centre = mark("none") if q.dirt else mark("solid solid" if q.left.n + q.right.n > 2 else "broken", "yellow") if both else mark("solid"); sides = {}
        for si, lanes in body.items():
            sg = (-1 if si == 0 else 1) * m; x = []
            for l, (kind, r, link, last) in enumerate(lanes):
                k = [tag("link", [tag(n, id=sg * v) for n, v in zip(("predecessor", "successor"), link) if v])] if any(link) else []; k += rec("width", "sOffset", r)
                if kind == "driving": k.append(mark("none" if q.dirt else "solid" if last else "broken"))
                if q.dirt and kind == "driving": k.append(tag("material", sOffset=0, surface="dirt", friction=.6, roughness=.03))
                if kind == "sidewalk": k.append(tag("height", sOffset=0, inner=.15, outer=.15))
                x.append((sg * (l + 1), tag("lane", k, id=sg * (l + 1), type=kind, level="false")))
            if x: sides["left" if sg > 0 else "right"] = tag("left" if sg > 0 else "right", [v for _, v in sorted(x, reverse=True)])
        out.append(tag("laneSection", [sides[k] for k in ("left",) if k in sides] + [tag("center", [tag("lane", [centre], id=0, type="none", level="false")])] + [sides[k] for k in ("right",) if k in sides], s=s0))
    return tag("lanes", rec("laneOffset", "s", [(s, tuple(m * v for v in k)) for s, k in offs]) + out), spans

def write(path, edges, junctions, hs, plane, left_hand, note, land=(), boats=(), houses=()):
    m = -1 if left_hand else 1; rule = "LHT" if left_hand else "RHT"; out, tail, ctl = [], [], []; at = {n: j for j in junctions for n in j.nodes}; ids = {e: i + 1 for i, e in enumerate(edges)}; nid = len(edges) + 1; jid = {j: 1_000_000 + i for i, j in enumerate(junctions)}; sid = 1; lights = {}
    arm = {(a.edge, a.end): a for j in junctions for a in j.arms}; length = 0.0
    for e in edges:
        c = e.course.cut(e.cut[0], e.len - e.cut[1]); plan, L = geometry(c.p, m); lanes, spans = sections(e, m, at); length += L; b = []; loop = e.end(0) == e.end(1) and e.end(0) not in at
        if loop: b.append(tag("link", [tag("predecessor", elementType="road", elementId=ids[e], contactPoint="end"), tag("successor", elementType="road", elementId=ids[e], contactPoint="start")]))
        else:
            k = [tag(n, elementType="junction", elementId=jid[at[e.end(i)]]) for i, n in enumerate(("predecessor", "successor")) if e.end(i) in at]
            if k: b.append(tag("link", k))
        for s0, _, q in spans: b.append(tag("type", [tag("speed", max=round(q.speed, 2), unit="km/h")], s=s0, type="motorway" if q.rank > 8 else "town"))
        b.append(plan)
        if hs[e]: s, v, d = hs[e]; b.append(tag("elevationProfile", [tag("elevation", s=s[i], a=v[i], b=d[i], c=(3 * (v[i + 1] - v[i]) / (s[i + 1] - s[i]) - 2 * d[i] - d[i + 1]) / (s[i + 1] - s[i]), d=(2 * (v[i] - v[i + 1]) / (s[i + 1] - s[i]) + d[i] + d[i + 1]) / (s[i + 1] - s[i]) ** 2) for i in range(len(s) - 1)]))
        b.append(lanes); objects, signals = [], []
        def zebra(s, q, w=None): w = w or q.left.wide + q.right.wide; objects.append(tag("object", [tag("outline", [tag("cornerLocal", u=u * 1.5, v=v * w / 2, z=0) for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))])], id=len(objects), type="crosswalk", s=s, t=0, zOffset=0, hdg=0, pitch=0, roll=0, length=3, width=w, orientation="none"))
        def sign(s, q, against, kind, value=-1, dynamic="no", half=None):
            nonlocal sid; sid += 1; sd = q.left if against else q.right; t = (half or (q.left.wide + q.right.wide) / 2) + .5; walk = sd.walk
            signals.append(tag("signal", id=sid, s=s, t=m * (t if against else -t), zOffset=.15 if walk else 0, hOffset=0, dynamic=dynamic, orientation="-" if against else "+", country="OpenDRIVE" if dynamic == "yes" else "DE", type=kind, subtype="-1", value=value, height=1, width=1)); return sid
        put = []
        for end in (0, 1):
            a = arm.get((e, end)); q = spans[-1 if end else 0][2]
            if a is None: continue
            here = lambda d: max(min(L - d if end else d, L - .3), .3); far = L >= 16
            if a.zebra and far: zebra(here(2.6), q, 2 * a.half); put.append(here(2.6))
            back = 5.4 if a.zebra and far else 1.2; j = at[e.end(end)]
            if a.into.n and j.lights: lights.setdefault(j, []).append((sign(here(back), q, end == 0, "1000001", dynamic="yes", half=a.half), a.ahead))
            elif a.sign: sign(here(back), q, end == 0, a.sign, half=a.half)
        for s in sorted(e.zebra):
            q = next((q for a, b_, q in spans if a <= s <= b_), None)
            if q and q.left.walk and q.right.walk and 16 < s < L - 16 and all(abs(s - x) > 15 for x in put) and all(min(abs(s - a), abs(s - b_)) > 2 for a, b_, _ in spans): zebra(s, q); put.append(s)
        last = None
        for s0, s1, q in spans:
            if q.signed and s1 - s0 > 60 and q.speed != last:
                for against, sd in ((False, q.right), (True, q.left)):
                    s = s1 - 25 if against else s0 + 25
                    if sd.n and round(q.speed) in (30, 40, 50) and all(abs(s - x) > 4 for x in put): sign(s, q, against, "274", round(q.speed))
            last = q.speed
        for s0, s1, q in spans:                                            # one-way streets say so at both ends
            if q.oneway and not q.ring and 1 <= q.rank < 5.4 and L > 40 and not q.dirt:
                for s, against, kind in ((s0 + 9 if q.oneway > 0 else s1 - 9, q.oneway < 0, "220"), (s1 - 1 if q.oneway > 0 else s0 + 1, q.oneway > 0, "267")):
                    if all(abs(s - x) > 3 for x in put): sign(s, q, against, kind)
        for kind, s0, s1 in works(e, hs[e]):
            if kind == "cut": b.append(tag("userData", code="cut", value=f"{F(s0)} {F(s1)}"))
            else: objects.append(tag(kind, id=f"{kind}{len(objects)}", s=s0, length=s1 - s0, type="concrete" if kind == "bridge" else "standard", **({} if kind == "bridge" else dict(lighting=.5, daylight=0))))
        if objects: b.append(tag("objects", objects))
        if signals: b.append(tag("signals", signals))
        out.append(tag("road", b, name=spans[0][2].name, length=L, id=ids[e], junction=-1, rule=rule))
    for j in junctions:
        con = []; dirt = all(a.q.dirt for a in j.arms); over = lambda L: [tag("objects", [tag("bridge", id="bridge", s=0, length=L, type="concrete")])] if j.h > PIERS else []; z = [tag("elevationProfile", [tag("elevation", s=0, a=j.h, b=0, c=0, d=0)])]; plain = tag("center", [tag("lane", id=0, type="none", level="false")])
        def ends(a, b): return [tag("predecessor", elementType="road", elementId=ids[a.edge], contactPoint="end" if a.end else "start"), tag("successor", elementType="road", elementId=ids[b.edge], contactPoint="end" if b.end else "start")]
        for a, i, b, o, geo, w0, w1, hard in j.roads:
            plan, L = geometry(geo, m); w = ease(w0, w1, L); lane = tag("lane", [tag("link", [tag("predecessor", id=m * a.id_in(i)), tag("successor", id=m * b.id_out(o))]), *rec("width", "sOffset", [(0, w)]), *([tag("material", sOffset=0, surface="dirt", friction=.6, roughness=.03)] if dirt else [])], id=-m, type="driving", level="false"); side = "right" if m > 0 else "left"; more = [tag("lane", rec("width", "sOffset", [(0, ease(*hard, L))]), id=-2 * m, type="shoulder", level="false")] if any(hard) else []; body = [plain, tag(side, [lane, *more][::m])]
            out.append(tag("road", [tag("link", ends(a, b)), plan, *z, tag("lanes", rec("laneOffset", "s", [(0, tuple(m * v / 2 for v in w))]) + [tag("laneSection", body if m > 0 else body[::-1], s=0)]), *over(L)], name="", length=L, id=nid, junction=jid[j], rule=rule))
            con.append(tag("connection", [tag("laneLink", **{"from": m * a.id_in(i), "to": -m})], id=len(con), incomingRoad=ids[a.edge], connectingRoad=nid, contactPoint="start")); nid += 1
        mid = np.mean([a.p for a in j.arms], 0); order = sorted(j.arms, key=lambda a: math.atan2(*(a.p - mid)[::-1]))      # pavements around the corners
        for a, b in zip(order, order[1:] + order[:1]):
            if a is b or not (a.into.walk and b.out.walk): continue
            p0 = a.p - leftof(a.ahead) * a.half; p1 = b.p + leftof(b.ahead) * b.half; h0, h1 = a.ahead, b.ahead + pi
            if np.hypot(*(p1 - p0)) < .5 or wrap(h1 - h0) < -2.6: continue
            geo = round_ring(p0, h0, p1, h1, j.circle[0], j.circle[2]) if j.circle else None
            plan, L = geometry(geo or turn(p0, h0, p1, h1), m); lane = tag("lane", [*rec("width", "sOffset", [(0, (WALK, 0.0, 0.0, 0.0))]), tag("height", sOffset=0, inner=.15, outer=.15)], id=-m, type="sidewalk", level="false"); body = [plain, tag("right" if m > 0 else "left", [lane])]
            out.append(tag("road", [tag("link", ends(a, b)), plan, *z, tag("lanes", [tag("laneSection", body if m > 0 else body[::-1], s=0)]), *over(L)], name="", length=L, id=nid, junction=jid[j], rule=rule)); nid += 1
        if j.circle:                                                      # the island: a raised disc
            c, r, _ = j.circle; plan, L = geometry([(c[0], c[1] - r, 0.0, 2 * pi * r, 1 / r)], m); lane = tag("lane", [*rec("width", "sOffset", [(0, (r - .05, 0.0, 0.0, 0.0))]), tag("height", sOffset=0, inner=.15, outer=.15)], id=m, type="median", level="false"); body = [tag("left" if m > 0 else "right", [lane]), plain]
            out.append(tag("road", [plan, *z, tag("lanes", [tag("laneSection", body if m > 0 else body[::-1], s=0)])], name="", length=L, id=nid, junction=jid[j], rule=rule)); nid += 1
        left, mine = lights.get(j, [])[:], []
        while left:                                                       # opposite directions share a phase
            c = left.pop(0); g = [c] + [q for q in left if abs(math.cos(q[1] - c[1])) > .75]; left = [q for q in left if q not in g]; k = 2_000_000 + len(ctl); ctl.append(tag("controller", [tag("control", signalId=q[0], type="0") for q in g], id=k, name=f"C{k}", sequence=len(mine))); mine.append(tag("controller", id=k, sequence=len(mine)))
        if con: tail.append(tag("junction", con + mine, id=jid[j], name=f"J{jid[j]}"))
        else: tail.append(tag("junction", [], id=jid[j], name=f"J{jid[j]}"))
    P2 = lambda r: " ".join(f"{x:.2f},{m * y:.2f}" for x, y in r); extra = [tag("userData", code=k, value=";".join(P2(r) for r in rings)) for k, rings in land] + [tag("userData", code="ferry", value=P2(r)) for r in boats] + [tag("userData", code="building", value=f"{h:.1f};{P2(r)}") for h, r in houses]
    head = tag("header", [f"<geoReference><![CDATA[+proj=tmerc +lat_0={plane.lat!r} +lon_0={plane.lon!r} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs]]></geoReference>", *extra], revMajor=1, revMinor=7, name="", version="1", north=0, south=0, east=0, west=0, vendor="streetloom")
    with open(path, "w", encoding="utf-8", newline="\n") as f: f.write('<?xml version="1.0" encoding="UTF-8"?>\n<!-- ' + CREDIT + " -->\n<OpenDRIVE>\n" + "\n".join([head, *out, *ctl, *tail]) + "\n</OpenDRIVE>\n")
    return dict(roads=len(edges), junctions=len(junctions), lights=sum(j.lights for j in junctions), kilometres=round(length / 1e3, 2), buildings=len(houses), notes=dict(note))

def convert(source, target, left_hand=False, service=False, bounds=None, tracks=False, houses=None):
    """Writes the OpenDRIVE map `target` from the OpenStreetMap file `source` and says what is in it.

    `left_hand`: traffic keeps left. The file does not say so; for Great Britain, Japan, Thailand and others it must be set.
    `service`: also take service roads, but not driveways and the aisles of car parks. `tracks`: also farm and forest tracks. `bounds`: (south, west, north, east) in
    degrees; by default the bounds of the file. At most 7.6 km fit. `houses`: True takes the buildings of the file, False makes them up; by default they are taken
    when the file has at least 10 for every kilometre of road."""
    note = Counter(); nodes, ways, rels, box = load(source); box = tuple(bounds) if bounds else box
    if box is None:
        used = [nodes[n] for _, r, t in ways if t.get("highway") in KINDS for n in r if n in nodes]
        if not used: raise ValueError(f"{source} has no roads for cars")
        lat, lon = [n[0] for n in used], [n[1] for n in used]; mid = ((min(lat) + max(lat)) / 2, (min(lon) + max(lon)) / 2)
    else: mid = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    plane = Plane(round(mid[0], 7), round(mid[1], 7)); P, edges, keys = read_net(nodes, ways, plane, box, service, left_hand, note, tracks)
    if not edges: raise ValueError(f"{source} has no roads for cars" + (" in these bounds" if box else ""))
    for e in edges: shape(e, P, left_hand, note)
    squeeze(edges, note); pavements(edges); group, find = cluster(edges, keys, note); bans = {}
    for members, t in rels:
        r = t.get("restriction", t.get("restriction:motorcar", ""))
        if t.get("type") != "restriction" or not r.startswith(("no_", "only_")) or "motorcar" in t.get("except", ""): continue
        a, b = [i for k, i, role in members if k == "way" and role == "from"], [i for k, i, role in members if k == "way" and role == "to"]; via = [i for k, i, role in members if k == "node" and role == "via"]
        if not via: note["turn restrictions over a way, ignored"] += 1; continue
        for w in a: bans.setdefault((w, via[0]), (set(), set()))[r.startswith("only_")].update(b)
    junctions = []; arms, inner = defaultdict(list), defaultdict(list)
    for e in edges:
        if e.inner:
            for n in [n for n in (e.end(0), e.end(1)) if n in keys][:1]: inner[find(n)].append(e)
            continue
        for i in (0, 1):
            if e.end(i) in keys: arms[find(e.end(i))].append(Arm(e, i))
    for c, ns in group.items():
        if arms[c]: junctions.append(Junction(len(junctions), ns, arms[c], inner[c]))
    roads = [e for e in edges if not e.inner]
    if not roads: raise ValueError(f"{source}: every road is too short to drive on")
    for j in junctions: connect(j, bans)
    land, boats = areas(nodes, ways, rels, plane, P, left_hand, note); hs = heights(roads, junctions, find, note, [r for k, r in land if k == "water"]); furnish(roads, junctions, nodes, P, find, note)
    real = [] if houses is False else buildings(nodes, ways, rels, plane, P, left_hand, note)
    if houses is None and len(real) < LEAST_BUILDINGS * sum(e.len for e in roads) / 1e3: real = []
    return write(target, roads, junctions, hs, plane, left_hand, note, land, boats, real)

@contextlib.contextmanager
def opened(path):
    """The path of an OpenDRIVE file for any map: OpenStreetMap and Lanelet2 files are converted to one that lasts as long as the block."""
    path = os.fspath(path) if path else path
    if not path or os.path.splitext(os.fspath(path))[1].lower() not in (".osm", ".json"): yield path; return
    with tempfile.TemporaryDirectory() as d: 
        t = os.path.join(d, "map.xodr"); from .standards import is_lanelet2, read_lanelet2
        if path.lower().endswith(".osm") and is_lanelet2(path): read_lanelet2(path).save(t)
        else: convert(path, t)
        yield t

def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(prog="python -m streetloom.osm", description="Turns an OpenStreetMap file into an OpenDRIVE map for streetloom."); a.add_argument("source"); a.add_argument("target"); a.add_argument("--left-hand", action="store_true", help="traffic keeps left"); a.add_argument("--service", action="store_true", help="also take service roads"); a.add_argument("--tracks", action="store_true", help="also take farm and forest tracks"); a.add_argument("--houses", choices=("auto", "real", "made-up"), default="auto", help="the buildings of the file, or invented ones; auto takes those of the file when it has at least 10 for every kilometre of road"); a.add_argument("--bounds", type=float, nargs=4, metavar=("SOUTH", "WEST", "NORTH", "EAST"))
    a = a.parse_args(argv); r = convert(a.source, a.target, a.left_hand, a.service, a.bounds, a.tracks, dict(auto=None, real=True).get(a.houses, False)); print(f"{a.target}: {r['kilometres']} km of road, {r['roads']} roads, {r['junctions']} junctions, {r['lights']} of them with lights, {r['buildings']} buildings")
    for k, n in r["notes"].items(): print(f"  {n} x {k}")
    print(CREDIT)
if __name__ == "__main__": sys.exit(main())

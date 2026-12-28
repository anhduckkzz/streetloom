"""Writes maps/hills.xodr, a small invented town for testing the OpenDRIVE reader: every kind of geometry, slopes, banked
curves, lanes that change width, roads that meet with and without a junction, traffic lights, stop and yield signs, crosswalks.
Also writes maps/hills.truth.txt (road, s, lane, x, y, z, heading): points on lane borders found by numerical integration here, to check the reader against.
Usage: python tools/make_map.py [maps/hills.xodr]"""
import math, random, sys
from pathlib import Path
import numpy as np

rnd = random.Random(7); pi = math.pi
def wrap(a): return (a + pi) % (2 * pi) - pi
def unit(h): return np.array([math.cos(h), math.sin(h)])
def right(h): return np.array([math.sin(h), -math.cos(h)])

# ---- geometry: each piece is (kind, x, y, hdg, length, attributes); `walk` integrates it with no closed forms
def curvature(kind, a, s, L):
    return 0.0 if kind == "line" else a["curvature"] if kind == "arc" else a["curvStart"] + (a["curvEnd"] - a["curvStart"]) * s / L
def walk(piece, s, n=2000):
    """Position and heading `s` metres into a piece."""
    kind, x, y, h, L, a = piece
    if kind in ("line", "arc", "spiral"):
        if s == 0: return np.array([x, y]), h
        t = (np.arange(n) + .5) * s / n; th = h + np.cumsum(np.concatenate([[0], [curvature(kind, a, (k + .5) * s / n, L) for k in range(n)]])) * s / n
        mid = (th[:-1] + th[1:]) / 2; return np.array([x + np.cos(mid).sum() * s / n, y + np.sin(mid).sum() * s / n]), th[-1]
    if kind == "poly3": f = lambda p: (p, a["a"] + a["b"] * p + a["c"] * p * p + a["d"] * p ** 3); g = lambda p: (np.ones_like(p), a["b"] + 2 * a["c"] * p + 3 * a["d"] * p * p); end = a["_u"]
    else: f = lambda p: tuple(a["a" + c] + a["b" + c] * p + a["c" + c] * p * p + a["d" + c] * p ** 3 for c in "UV"); g = lambda p: tuple(a["b" + c] + 2 * a["c" + c] * p + 3 * a["d" + c] * p * p for c in "UV"); end = 1.0 if a["pRange"] == "normalized" else L
    if kind == "poly3":  # s is arc length
        p = np.linspace(0, end, 20001); d = np.hypot(*g((p[1:] + p[:-1]) / 2)) * end / 20000; p = float(np.interp(s, np.concatenate([[0], np.cumsum(d)]), p))
    else: p = s / L * end
    u, v = f(p); du, dv = g(np.float64(p)); c, q = math.cos(h), math.sin(h); return np.array([x + c * u - q * v, y + q * u + c * v]), h + math.atan2(dv, du)
def hermite(p0, h0, p1, h1, k=None, normalized=True):
    d = np.linalg.norm(p1 - p0); th = abs(wrap(h1 - h0)); m = k or (d if th < .05 else d / math.cos(th / 4) ** 2)
    c, s = math.cos(h0), math.sin(h0); loc = lambda v: np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]]); q = loc(p1 - p0); t0, t1 = np.array([m, 0.0]), loc(unit(h1)) * m
    C, D = 3 * q - 2 * t0 - t1, -2 * q + t0 + t1; x = (np.arange(4000) + .5) / 4000; L = float(np.hypot(*[t0[i] + 2 * C[i] * x + 3 * D[i] * x * x for i in (0, 1)]).mean()); e = 1.0 if normalized else L
    return [("paramPoly3", *p0, h0, L, dict(aU=0, bU=t0[0] / e, cU=C[0] / e ** 2, dU=D[0] / e ** 3, aV=0, bV=0, cV=C[1] / e ** 2, dV=D[1] / e ** 3, pRange="normalized" if normalized else "arcLength"))]
def line(p0, p1): d = p1 - p0; return [("line", *p0, math.atan2(d[1], d[0]), float(np.hypot(*d)), {})]
def poly3(p0, h0, p1, h1):
    c, s = math.cos(h0), math.sin(h0); d = p1 - p0; U, V = c * d[0] + s * d[1], -s * d[0] + c * d[1]; m = math.tan(wrap(h1 - h0)); dd = (m * U - 2 * V) / U ** 3; cc = (V - dd * U ** 3) / U ** 2
    x = (np.arange(20000) + .5) * U / 20000; return [("poly3", *p0, h0, float(np.hypot(1, 2 * cc * x + 3 * dd * x * x).mean() * U), dict(a=0, b=0, c=cc, d=dd, _u=U))]
def solve(make, x):
    """Newton's method: `make(x)` gives a list of pieces and the miss at its end."""
    for _ in range(60):
        f = make(x)[1]
        if np.abs(f).max() < 1e-10: break
        J = np.array([(make(x + np.eye(len(x))[k] * 1e-6)[1] - f) / 1e-6 for k in range(len(x))]).T; x = x - np.linalg.solve(J, f)
    r, f = make(x); assert np.abs(f).max() < 1e-7, f; return r
def spiral(p0, h0, p1, h1):
    D = np.linalg.norm(p1 - p0)
    def make(x):
        L = x[2] * D; r = ("spiral", *p0, h0, L, dict(curvStart=x[0] / D, curvEnd=x[1] / D)); p, h = walk(r, L, 600); return [r], np.array([*(p - p1) / D, wrap(h - h1)])
    r = solve(make, np.array([wrap(h1 - h0), wrap(h1 - h0), 1.0]) + [1e-3, -1e-3, 0]); e, h = walk(r[0], r[0][4]); assert np.linalg.norm(e - p1) < 1e-3; return r
def arcs(p0, h0, p1, h1):
    """Line, arc, arc, line."""
    D = np.linalg.norm(p1 - p0); a0 = .12 * D
    def make(x):
        out, p, h = [], p0, h0
        for kind, L, k in [("line", a0, 0), ("arc", x[2] * D, x[0] / D), ("arc", x[2] * D, x[1] / D)]: r = (kind, *p, h, L, dict(curvature=k) if kind == "arc" else {}); out.append(r); p, h = walk(r, L, 400)
        q = p1 - unit(h1) * a0; return out + [("line", *q, h1, a0, {})], np.array([*(p - q) / D, wrap(h - h1)])
    return solve(make, np.array([wrap(h1 - h0), wrap(h1 - h0), .4]) + [1e-2, -1e-2, 0])

# ---- the network
KIND = {"main": dict(drive=[3.5, 3.5], park=2.2, walk=3.2, speed=50), "street": dict(drive=[3.25], park=0.0, walk=2.6, speed=30), "lane": dict(drive=[3.25], park=2.0, walk=2.6, speed=30)}
COLS, ROWS = 4, 3; node = {}
for j in range(ROWS):
    for i in range(COLS): node[i, j] = np.array([i * 175.0 + rnd.uniform(-22, 22), j * 160.0 + rnd.uniform(-20, 20)])
height = {k: 4.5 * math.sin(p[0] / 140) + 4.0 * math.cos(p[1] / 95 + 1) + 9 for k, p in node.items()}
links = []
for (i, j) in node:
    if (i + 1, j) in node: links.append(((i, j), (i + 1, j), "main" if j == 1 else "lane" if j == 0 else "street"))
    if (i, j + 1) in node and (i, j) != (2, 0): links.append(((i, j), (i, j + 1), "main" if i == 1 else "street"))
arms = {k: [] for k in node}                                   # node -> [(link, "start" | "end")]
for n, (a, b, _) in enumerate(links): arms[a].append((n, "start")); arms[b].append((n, "end"))
R = {k: 19.0 if len(v) > 2 else 0.0 for k, v in arms.items()}
def bearing(n, at): a, b, _ = links[n]; d = node[b] - node[a] if at == "start" else node[a] - node[b]; return math.atan2(d[1], d[0])
head = {}
for k, v in arms.items():
    if len(v) == 2:                                            # a bend: both roads share one tangent
        h0, h1 = (bearing(*x) for x in v); t = math.atan2(*(unit(h0) - unit(h1))[::-1]); head[v[0]], head[v[1]] = t, t + pi
    else:
        for x in v: head[x] = bearing(*x) + rnd.uniform(-.2, .2)
roads, junctions, controllers, truth = [], [], [], []
def cubic(v0, v1, L, s0=0.0, s1=0.0): return (v0, s0, (3 * (v1 - v0) / L - 2 * s0 - s1) / L, (2 * (v0 - v1) / L + s0 + s1) / L ** 2)
def road(**k): roads.append(dict(dict(junction=-1, pred=None, succ=None, signals=[], objects=[], bank=[(0, 0, 0, 0, 0)], offset=[(0, 0, 0, 0, 0)]), id=len(roads) + 1, **k)); return roads[-1]
def strips(kind, L):
    """Lanes from the centre outwards: (type, width records, height above the road)."""
    k = KIND[kind]; o = [("driving", [(0, w, 0, 0, 0)], 0.0) for w in k["drive"]]; w = k["park"]
    if w: o.append(("parking", [(0, 0, 0, 0, 0), (6, *cubic(0, w, 8)), (14, w, 0, 0, 0), (L - 14, *cubic(w, 0, 8)), (L - 6, 0, 0, 0, 0)], 0.0))
    return o + [("sidewalk", [(0, k["walk"], 0, 0, 0)], .15)]
shapes = ["spiral", "arcs", "poly3", "hermite", "hermite_length"]
for n, (a, b, kind) in enumerate(links):
    h0, h1 = head[n, "start"], head[n, "end"] + pi; p0, p1 = node[a] + unit(h0) * R[a], node[b] - unit(h1) * R[b]; shape = shapes[n % len(shapes)]
    geo = {"spiral": spiral, "arcs": arcs, "poly3": poly3, "hermite": hermite, "hermite_length": lambda *q: hermite(*q, normalized=False)}[shape](p0, h0, p1, h1)
    L = sum(g[4] for g in geo); s = strips(kind, L); z0, z1 = height[a], height[b]
    k = road(name=f"{kind} {n}", geo=geo, L=L, z=[(0, *cubic(z0, z1, L))], left=s, right=s, speed=KIND[kind]["speed"], kind=kind, twoway=True)
    if shape == "spiral" and L > 60: k["bank"] = [(0, 0, 0, 0, 0), (20, *cubic(0, .05, 15)), (35, .05, 0, 0, 0), (L - 35, *cubic(.05, 0, 15)), (L - 20, 0, 0, 0, 0)]
for k, v in arms.items():
    if len(v) == 2:
        for x, y in (v, v[::-1]): roads[x[0]]["pred" if x[1] == "start" else "succ"] = ("road", roads[y[0]]["id"], y[1])
        continue
    J = dict(id=1000 + len(junctions), name=f"J{len(junctions)}", con=[], ctl=[], prio=[]); junctions.append(J); order = sorted(v, key=lambda x: head[x] % (2 * pi)); lights = sum(roads[x[0]]["kind"] == "main" for x in v) >= 3 or k == (1, 0)
    for x in v: roads[x[0]]["pred" if x[1] == "start" else "succ"] = ("junction", J["id"], None)
    for i, x in enumerate(order):
        A = roads[x[0]]; hin = head[x] + pi; da = KIND[A["kind"]]["drive"]
        for y in order:
            if y == x: continue
            B = roads[y[0]]; hout = head[y]; db = KIND[B["kind"]]["drive"]; turn = wrap(hout - hin); sort = "s" if abs(turn) < .7 else "l" if turn > 0 else "r"
            if sort == "s": pairs = [(q, min(q, len(db) - 1)) for q in range(len(da)) if q < len(db)]
            elif sort == "l": pairs = [(0, 0)]
            else: pairs = [(len(da) - 1, len(db) - 1)]
            for la, lb in pairs:
                p0 = node[k] + unit(head[x]) * R[k] + right(hin) * sum(da[:la]); p1 = node[k] + unit(hout) * R[k] + right(hout) * sum(db[:lb])
                d = p1 - p0; straight = abs(turn) < 1e-3 and abs(d @ right(hin)) < 1e-3; geo = line(p0, p1) if straight else hermite(p0, hin, p1, hout); L = geo[0][4]; lanes = [("driving", [(0, *cubic(da[la], db[lb], L))], 0.0)]
                sa, sb = (-(la + 1) if x[1] == "end" else la + 1), (-(lb + 1) if y[1] == "start" else lb + 1); lk = [(sa, sb)]
                rightmost = max((q for q in order if q != x), key=lambda q: -wrap(head[q] - hin))
                if y == rightmost and la == len(da) - 1 and lb == len(db) - 1:
                    lanes.append(("sidewalk", [(0, *cubic(KIND[A["kind"]]["walk"], KIND[B["kind"]]["walk"], L))], .15)); na, nb = len(strips(A["kind"], 99)), len(strips(B["kind"], 99)); lk.append((-na if x[1] == "end" else na, -nb if y[1] == "start" else nb))
                c = road(name="", geo=geo, L=L, z=[(0, height[k], 0, 0, 0)], left=[], right=lanes, speed=None, kind="link", twoway=False, junction=J["id"], pred=("road", A["id"], x[1]), succ=("road", B["id"], y[1]), lanelink=lk); J["con"].append((A["id"], c["id"], [(q[0], -1 - i) for i, q in enumerate(lk)]))
        # crosswalk, and a light, stop or yield sign for whoever comes in
        half = sum(da); at = A["L"] - 2.6 if x[1] == "end" else 2.6; A["objects"].append(dict(type="crosswalk", s=at, t=0.0, length=3.0, width=2 * half))
        o = "+" if x[1] == "end" else "-"; side = -1 if o == "+" else 1; s = A["L"] - 5.4 if o == "+" else 5.4; t = side * (half + .5)
        if lights: sid = 5000 + 10 * J["id"] + i; A["signals"].append(dict(id=sid, s=s, t=t, dynamic="yes", type="1000001", country="OpenDRIVE", value=None, o=o, z=.15)); J["ctl"].append((sid, head[x], A["kind"]))
        elif A["kind"] != "main" and (len(v) == 3 and all(abs(abs(wrap(head[x] - head[y])) - pi) > .7 for y in v if y != x) or any(roads[y[0]]["kind"] == "main" for y in v)): A["signals"].append(dict(id=5000 + 10 * J["id"] + i, s=s, t=t, dynamic="no", type="206" if rnd.random() < .5 else "205", country="DE", value=None, o=o, z=.15))
    if J["ctl"]:                                                # opposite arms share a phase
        left = J["ctl"][:]; J["ctl"] = []
        while left:
            c = left.pop(0); g = [c] + [q for q in left if abs(abs(wrap(q[1] - c[1])) - pi) < .7]; left = [q for q in left if q not in g]; controllers.append((9000 + len(controllers), [q[0] for q in g])); J["ctl"].append(controllers[-1][0])
for r in roads:
    if r["speed"] and r["L"] > 60: r["signals"] += [dict(id=8000 + r["id"], s=25.0, t=-(sum(KIND[r["kind"]]["drive"]) + KIND[r["kind"]]["park"] + .4), dynamic="no", type="274", country="DE", value=r["speed"], o="+", z=.15)]

# ---- truth: points on lane borders, 5 per road
def poly(rec, s): r = [q for q in rec if q[0] <= s + 1e-12][-1]; d = s - r[0]; return r[1] + r[2] * d + r[3] * d * d + r[4] * d ** 3
def point(r, s, t):
    at = s
    for g in r["geo"]:
        if at <= g[4] + 1e-9: break
        at -= g[4]
    p, h = walk(g, min(at, g[4])); b = poly(r["bank"], s); q = p - right(h) * t * math.cos(b); return [*q, poly(r["z"], s) + t * math.sin(b)], h
for r in roads:
    for f in (.0, .21, .5, .83, 1.0):
        s = f * r["L"]
        for side, lanes in ((1, r["left"]), (-1, r["right"])):
            t = 0.0
            for i, (kind, w, hgt) in enumerate(lanes): t += side * poly(w, min(s, r["L"] - 1e-9)); p, h = point(r, s, t); truth.append(dict(road=r["id"], s=s, lane=side * (i + 1), p=[round(float(v), 6) for v in p], hdg=round(wrap(float(h)), 7)))

# ---- XML
F = lambda v: v if isinstance(v, str) else repr(round(float(v), 12)) if not isinstance(v, int) else str(v)
def tag(n, body=None, **a): s = "<" + n + "".join(f' {k}="{F(v)}"' for k, v in a.items()); return s + "/>" if not body else s + ">\n" + "\n".join(body) + f"\n</{n}>"
rec = lambda n, k, rows: [tag(n, **{k: q[0]}, a=q[1], b=q[2], c=q[3], d=q[4]) for q in rows]
def lane_xml(r, side, i, n, spec):
    kind, w, hgt = spec; lid = side * (i + 1); b = []; L = r["L"]
    if r["junction"] >= 0: b.append(tag("link", [tag("predecessor", id=r["lanelink"][i][0]), tag("successor", id=r["lanelink"][i][1])]))
    else:
        q = []
        for name, e in (("predecessor", r["pred"]), ("successor", r["succ"])):
            if e and e[0] == "road": same = (name == "predecessor") == (e[2] == "end"); m = roads[e[1] - 1]; mine, theirs = r["right"], m["right"]; j = [x for x, z in enumerate(theirs) if z[0] == kind]; idx = [x for x, z in enumerate(mine) if z[0] == kind].index(i); q += [tag(name, id=(1 if same else -1) * side * (j[idx] + 1))] if idx < len(j) else []
        if q: b.append(tag("link", q))
    b += rec("width", "sOffset", w); outer = r[("left", "right")[side < 0]][i + 1:i + 2]
    if kind == "driving" and r["junction"] < 0:
        last = not outer or outer[0][0] != "driving"; b.append(tag("roadMark", sOffset=0, type="solid" if last else "broken", weight="standard", color="standard", width=.12, laneChange="none" if last else "both"))
    if kind == "sidewalk": b.append(tag("height", sOffset=0, inner=hgt, outer=hgt))
    return tag("lane", b, id=lid, type=kind, level="false")
out = []
for r in roads:
    b = [tag("link", [tag(n, elementType=e[0], elementId=e[1], **({"contactPoint": e[2]} if e[2] else {})) for n, e in (("predecessor", r["pred"]), ("successor", r["succ"])) if e])]
    if r["speed"]: b.append(tag("type", [tag("speed", max=r["speed"], unit="km/h")], s=0, type="town"))
    g, s = [], 0.0
    for k, x, y, h, L, a in r["geo"]: g.append(tag("geometry", [tag(k, **{n: v for n, v in a.items() if n[0] != "_"})], s=s, x=x, y=y, hdg=wrap(h), length=L)); s += L
    b += [tag("planView", g), tag("elevationProfile", rec("elevation", "s", r["z"])), tag("lateralProfile", rec("superelevation", "s", r["bank"]))]; sec = []
    if r["left"]: sec.append(tag("left", [lane_xml(r, 1, i, 0, q) for i, q in reversed(list(enumerate(r["left"])))]))
    centre = [] if r["junction"] >= 0 else [tag("roadMark", sOffset=0, type="solid solid" if r["kind"] == "main" else "broken", weight="standard", color="yellow", width=.12)]
    sec += [tag("center", [tag("lane", centre, id=0, type="none", level="false")]), tag("right", [lane_xml(r, -1, i, 0, q) for i, q in enumerate(r["right"])])]; b.append(tag("lanes", rec("laneOffset", "s", r["offset"]) + [tag("laneSection", sec, s=0)]))
    if r["objects"]: b.append(tag("objects", [tag("object", [tag("outline", [tag("cornerLocal", u=u * o["length"] / 2, v=v * o["width"] / 2, z=0) for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))])], id=i, type=o["type"], s=o["s"], t=o["t"], zOffset=0, hdg=0, pitch=0, roll=0, length=o["length"], width=o["width"], orientation="none") for i, o in enumerate(r["objects"])]))
    if r["signals"]: b.append(tag("signals", [tag("signal", id=q["id"], s=q["s"], t=q["t"], zOffset=q["z"], hOffset=0, dynamic=q["dynamic"], orientation=q["o"], country=q["country"], type=q["type"], subtype="-1", value=q["value"] or -1, height=1, width=1) for q in r["signals"]]))
    out.append(tag("road", b, name=r["name"], length=r["L"], id=r["id"], junction=r["junction"], rule="RHT"))
out += [tag("controller", [tag("control", signalId=q, type="0") for q in ids], id=c, name=f"C{c}", sequence=0) for c, ids in controllers]
for J in junctions: out.append(tag("junction", [tag("connection", [tag("laneLink", **{"from": f, "to": t}) for f, t in lk], id=i, incomingRoad=a, connectingRoad=c, contactPoint="start") for i, (a, c, lk) in enumerate(J["con"])] + [tag("controller", id=c, sequence=i) for i, c in enumerate(J["ctl"])], id=J["id"], name=J["name"]))
p = Path(sys.argv[1] if len(sys.argv) > 1 else "maps/hills.xodr"); p.parent.mkdir(exist_ok=True)
p.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!-- Invented by tools/make_map.py for streetloom. CC0. -->\n' + tag("OpenDRIVE", [tag("header", revMajor=1, revMinor=7, name="hills", version="1", north=0, south=0, east=0, west=0, vendor="streetloom")] + out) + "\n", encoding="utf-8", newline="\n")
p.with_suffix(".truth.txt").write_text("".join(f"{q['road']} {q['s']!r} {q['lane']} {q['p'][0]} {q['p'][1]} {q['p'][2]} {q['hdg']}\n" for q in truth), newline="\n"); print(p, len(roads), "roads", len(junctions), "junctions", len(truth), "points", f"{p.stat().st_size / 1024:.0f} KiB")
# do the pieces meet?
worst = 0
for r in roads:
    for a, b in zip(r["geo"], r["geo"][1:]): e, h = walk(a, a[4]); worst = max(worst, np.linalg.norm(e - np.array(b[1:3])))
    for k, (e, f) in (("pred", (r["pred"], 0)), ("succ", (r["succ"], 1))):
        if e and e[0] == "road" and r["junction"] < 0: m = roads[e[1] - 1]; worst = max(worst, np.linalg.norm(np.array(point(r, f * r["L"], 0)[0]) - point(m, m["L"] if e[2] == "end" else 0, 0)[0]))
print(f"largest gap {worst * 1000:.2f} mm")

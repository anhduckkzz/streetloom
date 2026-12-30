"""blender -b --factory-startup --python tools/car_loft.py -- tools/models [kind ...]
Draws the vehicles of tools/car_kinds.py from numbers alone, for tools/cars.py: cars, estates, off-roaders, pick-ups and vans here, trucks and buses in tools/car_hull.py.
How the skin is drawn (curves along the car, wheel openings cut by the lowest line, ends that wrap round, a cabin on top) follows art/coachwork.py of Strada,
MIT, Copyright (c) 2026 Leonxlnx and Strada contributors, see THIRD_PARTY.md. The vehicles themselves, their lamps, grilles, doors and wheels are our own: no make, no badge, no lettering.
Drawn with x across, y forward, z up, in metres; written as cars.py wants it, x forward and y left."""
import os, sys
from math import cos, sin, pi, sqrt, hypot, exp
from types import SimpleNamespace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import car_kinds

def clamp(x, a=0., b=1.): return min(b, max(a, x))
def mix(a, b, t): return a + (b - a) * t
def smooth(a, b, t): f = clamp((t - a) / (b - a)); return f * f * (3 - 2 * f)
def seq(a, b, n): return [mix(a, b, i / n) for i in range(n + 1)]
def curve(x, keys):
    """A smooth line through the keys that never runs past them."""
    if x <= keys[0][0]: return keys[0][1]
    if x >= keys[-1][0]: return keys[-1][1]
    i = next(i for i in range(len(keys) - 1) if x <= keys[i + 1][0]); (x0, y0), (x1, y1) = keys[i], keys[i + 1]; d = x1 - x0; t = (x - x0) / d; s = (y1 - y0) / d
    def slope(j):
        if j == 0 or j == len(keys) - 1: return s
        a = (keys[j][1] - keys[j - 1][1]) / (keys[j][0] - keys[j - 1][0]); b = (keys[j + 1][1] - keys[j][1]) / (keys[j + 1][0] - keys[j][0]); return 0. if a * b <= 0 else 2 * a * b / (a + b)
    m0, m1 = slope(i) * d, slope(i + 1) * d; return (2 * t ** 3 - 3 * t * t + 1) * y0 + (t ** 3 - 2 * t * t + t) * m0 + (3 * t * t - 2 * t ** 3) * y1 + (t ** 3 - t * t) * m1
def line(x, keys): return float(np.interp(x, [k[0] for k in keys], [k[1] for k in keys]))

def large(V, F, size):
    """Leaves out the separate pieces that are smaller than `size` across."""
    _, w = np.unique(np.round(V, 3), axis=0, return_inverse=True); T = w.reshape(-1)[F]; l = np.arange(T.max() + 1)
    while True:
        m = l[T].min(1); q = l.copy(); np.minimum.at(q, T.ravel(), np.repeat(m, 3)); q = q[q]
        if (q == l).all(): break
        l = q
    g = l[T[:, 0]]; lo = np.full((len(l), 3), 1e9); hi = -lo; P = V[F]; np.minimum.at(lo, g, P.min(1)); np.maximum.at(hi, g, P.max(1)); return np.linalg.norm(hi - lo, axis=1)[g] >= size
def lighter(V, F, M, count, size=0., flat=0., keep=8., near=2e-4):
    """About `count` triangles. flat: degrees within which neighbours of one material are joined first; with it the borders between materials are kept as they are for longer."""
    if size: k = large(V, F, size); F, M = F[k], M[k]
    names = sorted(set(M)); used, inv = np.unique(F, return_inverse=True); m = bpy.data.meshes.new("m"); m.from_pydata(V[used].tolist(), [], inv.reshape(-1, 3).tolist())
    for n in names: m.materials.append(bpy.data.materials.new(n))
    m.polygons.foreach_set("material_index", [names.index(x) for x in M]); o = bpy.data.objects.new("m", m); bpy.context.scene.collection.objects.link(o)
    w = o.modifiers.new("w", "WELD"); w.merge_threshold = near
    if flat:
        p = o.modifiers.new("p", "DECIMATE"); p.decimate_type = "DISSOLVE"; p.angle_limit = np.radians(flat); p.delimit = {"MATERIAL"}; o.modifiers.new("t", "TRIANGULATE")
        e = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = e; k = np.zeros(len(e.polygons), int); e.polygons.foreach_get("material_index", k); t = np.zeros(len(k) * 3, int); e.polygons.foreach_get("vertices", t); t = t.reshape(-1, 3)
        lo = np.full(len(e.vertices), 99); hi = np.zeros(len(e.vertices), int); np.minimum.at(lo, t.ravel(), np.repeat(k, 3)); np.maximum.at(hi, t.ravel(), np.repeat(k, 3)); g = o.vertex_groups.new(name="g"); g.add(np.where(lo == hi)[0].tolist(), 1., "REPLACE"); F = t
    d = o.modifiers.new("d", "DECIMATE"); d.ratio = min(1., count / len(F)); d.use_collapse_triangulate = True
    if flat: d.vertex_group = "g"; d.vertex_group_factor = keep
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); v = np.zeros(len(e.vertices) * 3); e.vertices.foreach_get("co", v); t = len(e.loop_triangles); f = np.zeros(t * 3, int); k = np.zeros(t, int); e.loop_triangles.foreach_get("vertices", f); e.loop_triangles.foreach_get("material_index", k)
    bpy.data.objects.remove(o); v, f, k = v.reshape(-1, 3), f.reshape(-1, 3), np.array(names)[k]; grid = .03
    while len(f) > 1.3 * count:                                          # many loose pieces cannot be collapsed further: draw near corners together
        grid *= 1.25; _, i, inv = np.unique(np.round(v / grid), axis=0, return_index=True, return_inverse=True); g = inv.reshape(-1)[f]; ok = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2]); v2, f2, k2 = v[i], g[ok], k[ok]
        if len(f2) <= 1.3 * count: return v2, f2, k2
    return v, f, k

class Skin:
    """The outer surface of a car and the ways to find a place on it."""
    def __init__(self, c):
        self.c = SimpleNamespace(**c); self.parts = []; self.tree = None; self.paths = {}
    def add(self, V, F, mat, flip=False, core=None):
        """Keeps a piece, turned so that it faces away from the middle of the car (or from `core`)."""
        V = np.float64(V); T = np.array([t for f in F for t in ([f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1))]); q = V[T]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); keep = np.linalg.norm(n, axis=1) > 1e-10; T, q, n = T[keep], q[keep], n[keep]
        if not len(T): return
        m = q.mean(1); o = np.stack([m[:, 0] * 0, np.clip(m[:, 1], self.c.tail + .7, self.c.nose - .7), m[:, 2] * 0 + .6], 1) if core is None else np.float64(core)
        if ((n * (m - o)).sum() < 0) != flip: T = T[:, ::-1]
        self.parts.append((V, T, mat))
    def both(self, V, F, mat, **k): self.add(V, F, mat, **k); core = k.pop("core", None); self.add(np.float64(V) * [-1, 1, 1], [f[::-1] for f in F], mat, core=None if core is None else np.float64(core) * [-1, 1, 1], **k)
    # ----- the body below the glass
    def top(self, y, a):
        c = self.c; W, B, H, rx, rz = (curve(y, k) for k in (c.width, c.waist, c.hood, c.roll, c.shoulder)); k = abs(a)
        if k <= .7:
            u = k / .7; f = smooth(.30, 1, u); x = (W - rx) * u; z = mix(H, B + rz, f) - .02 * u * u * (1 - f); z += smooth(c.axles[1] - .45, c.axles[1], y) * smooth(c.nose, c.nose - .35, y) * c.ridge * exp(-((u - .74) / .10) ** 2)
        else: t = (k - .7) / .3 * pi / 2; x = W - rx + rx * sin(t); z = B + rz * cos(t)
        return x * (-1 if a < 0 else 1), z
    def height(self, y, x):
        c = self.c; W, rx = curve(y, c.width), curve(y, c.roll)
        return self.top(y, abs(x) / (W - rx) * .7)[1] if abs(x) <= W - rx else curve(y, c.waist) + curve(y, c.shoulder) * sqrt(max(0, 1 - ((abs(x) - W + rx) / rx) ** 2))
    def arch(self, y, z): c = self.c; return hypot(y - c.axles[0 if y < c.mid else 1], max(0, z - c.r)) - (c.r + .032)
    def side(self, y, z):
        c = self.c; t = max(0, curve(y, c.waist) - z); d = self.arch(y, z); return curve(y, c.width) - curve(t, c.flank) * max(smooth(.02, .24, d), .9 * smooth(c.r + .06, c.floor + .06, z)) + .010 * smooth(.075, .02, d) * smooth(0, .10, t) - .004 * smooth(.008, -.002, d)
    def base(self, y): return self.c.floor
    def inset(self, e, x, z):
        c = self.c; y = c.tail if e < 0 else c.nose; q = clamp(abs(x) / self.side(y, z), 0, 1.04); a, b, d = c.plan[e > 0]; return curve(z, c.rear if e < 0 else c.front) + a * q * q + b * q ** 8 + d * q ** 16
    def wrap(self, x, y, z):
        """Draws both ends of the side and of the top round into the faces."""
        c = self.c
        def fade(t, h=.16): return 1. if t < 0 else 1 - t * t / (2 * h * (1 - h)) if t < h else 1 - (t - .5 * h) / (1 - h) if t < 1 - h else (1 - t) ** 2 / (2 * h * (1 - h)) if t < 1 else 0.
        back, front = c.axles[0] - c.r - .06, c.axles[1] + c.r + .06
        if y < back: q = x / self.side(y, z); y += self.inset(-1, q * self.side(c.tail, z), z) * fade((y - c.tail) / (back - c.tail))
        elif y > front: q = x / self.side(y, z); y -= self.inset(1, q * self.side(c.nose, z), z) * fade((c.nose - y) / (c.nose - front))
        return x, y, z
    def face(self, e, x, z): c = self.c; return x, (c.tail if e < 0 else c.nose) - e * self.inset(e, x, z), z
    def stations(self):
        c = self.c; out = []; w = c.tail
        for axle in c.axles:
            R = c.r + .032; a, b = axle - R - .025, axle + R + .025; out += [(y, self.base(y)) for y in seq(w, a, max(5, round((a - w) / .065)))[:-1]]
            out += [(axle - R - .025 * t * t, mix(c.r, self.base(a), t)) for t in seq(1, 0, 4)[:-1]] + [(axle + R * sin(t), c.r + R * cos(t)) for t in seq(-pi / 2, pi / 2, 20)] + [(axle + R + .025 * t * t, mix(c.r, self.base(b), t)) for t in seq(0, 1, 4)[1:-1]]; w = b
        return out + [(y, self.base(y)) for y in seq(w, c.nose, max(5, round((c.nose - w) / .065)))]
    def shell(self):
        c = self.c; body = self.stations(); half = seq(0, .7, 13)[:-1] + seq(.7, 1, 6); U = [-x for x in half[:0:-1]] + half; caps = []
        for e in (-1, 1):
            z0 = self.base(c.tail if e < 0 else c.nose); rows = seq(z0, c.join[e > 0], 17); upper = seq(0, 1, 5)[1:]; cap = []; y = c.tail if e < 0 else c.nose
            for j in range(len(rows) + len(upper)):
                r = []
                for u in U:
                    xt, zt = self.top(y, u); z = rows[min(j, len(rows) - 1)]
                    if j >= len(rows): z = mix(z, zt, upper[j - len(rows)])
                    r.append(self.face(e, xt / curve(y, c.width) * self.side(y, z), z))
                cap.append(r)
            caps.append(cap)
        n_side = len(caps[0]) - 1; verts, faces = [], []; high = (.14, .115, .09, .06, .03); low = n_side - len(high)
        for y, z0 in body:
            W, B = curve(y, c.width), curve(y, c.waist); D = B - z0; k = min(1, D / .17); side = []
            for i in range(n_side):
                z = mix(z0, B - .17 * k, i / low) if i < low else B - high[i - low] * k; t = (z - z0) / D                       # five rows stay with the line under the windows
                for e, edge, cap in ((-1, c.tail, caps[0]), (1, c.nose, caps[1])):
                    near = smooth(.40, 0, abs(y - edge))
                    if near > 0: t = mix(t, (cap[i][-1][2] - self.base(edge)) / (curve(edge, c.waist) - self.base(edge)), near)
                z = mix(z0, B, t); side.append(self.wrap(self.side(y, z), y, z))
            roof = [self.wrap(x, y, z) for x, z in (self.top(y, u) for u in U)]
            for edge, cap in ((c.tail, caps[0]), (c.nose, caps[1])):
                if abs(y - edge) < 1e-5: side = [q[-1] for q in cap[:-1]]; roof = cap[-1]
            verts += [(-x, y, z) for x, y, z in side] + list(roof) + side[::-1]
        n = len(U) + 2 * n_side; faces += [(j * n + i, j * n + i + 1, j * n + i + n + 1, j * n + i + n) for j in range(len(body) - 1) for i in range(n - 1)]
        for e, cap in zip((-1, 1), caps):
            start = 0 if e < 0 else (len(body) - 1) * n; idx = []
            for j, row in enumerate(cap):
                if j == n_side: idx.append(list(range(start + n_side, start + n_side + len(U)))); break
                idx.append([start + j] + list(range(len(verts), len(verts) + len(U) - 2)) + [start + n - 1 - j]); verts += row[1:-1]
            faces += [(a[k], a[k + 1], b[k + 1], b[k])[::-e] for a, b in zip(idx, idx[1:]) for k in range(len(U) - 1)]
        V = self.fair(np.float64(verts), np.int32(faces)); faces = self.bed(V, body, len(U), n_side, faces) if c.style["bed"] else faces; self.add(V, faces, c.style["paint"]); self.lower = V, faces
        for s in (-1, 1):                                                       # the edge of the openings, folded in, and the wells behind
            def fold(yz, t):
                y, z = yz; a = c.axles[0 if y < c.mid else 1]; r = Vector((y - a, max(0, z - c.r))); r = r.normalized() if r.length > 1e-6 else r; k = smooth(.04, 0, self.arch(y, z)); x, y0, z0 = self.wrap(s * self.side(y, z), y, z); return x - s * t[0], y0 - t[1] * r[0] * k, z0 - t[1] * r[1] * k
            for prof, mat in (([(0, 0), (.006, .004), (.014, .004)], c.style["paint"]), ([(.014, .004), (.40, .002)], "well")):
                v = [fold(b, t) for t in prof for b in body]; m = len(body); self.add(v, [(j * m + i, j * m + i + 1, j * m + m + i + 1, j * m + m + i) for j in range(len(prof) - 1) for i in range(m - 1)], mat, core=(s * .5, 0, 3.), flip=False)
            v = [fold(b, (.40, .002)) for b in body] + [(s * (self.side(*b) - .40), clamp(b[0], c.tail + .25, c.nose - .25), c.floor - .01) for b in body]; m = len(body); self.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "well")
        x, a, b, z = .62, c.tail + .22, c.nose - .24, c.floor - .015; self.add([(-x, a, z + .06), (x, a, z + .06), (x, a + .5, z), (-x, a + .5, z), (x, b - .4, z), (-x, b - .4, z), (x, b, z + .04), (-x, b, z + .04)], [(0, 1, 2, 3), (3, 2, 4, 5), (5, 4, 6, 7)], "dark")
    def bed(self, V, body, across, side, faces):
        """Cuts the load bed of a pick-up out of the top and builds its floor and walls."""
        c = self.c; n = across + 2 * side; a, b = c.tail + .075, c.rise[0][0] - .03; J = [j for j, (y, _) in enumerate(body) if a <= y <= b]; j0, j1 = J[0], J[-1]; k0, k1 = side + 6, side + across - 7; z = c.style["bed"][0]; inner = lambda j, k: V[j * n + k]
        gone = {j * (n - 1) + i for j in range(j0, j1) for i in range(k0, k1)}; m = "liner"
        for k in (k0, k1): R = [inner(j, k) for j in range(j0, j1 + 1)]; q = len(R); self.add(R + [(p[0], p[1], p[2] - .03) for p in R] + [(p[0], p[1], z) for p in R], [(h * q + i, h * q + i + 1, h * q + q + i + 1, h * q + q + i) for h in (0, 1) for i in range(q - 1)], m, core=(p := R[q // 2], (p[0] * 3, p[1], .8))[1])
        for j, o in ((j0, -9.), (j1, 9.)): R = [inner(j, k) for k in range(k0, k1 + 1)]; q = len(R); self.add(R + [(p[0], p[1], z) for p in R], [(i, i + 1, q + i + 1, q + i) for i in range(q - 1)], m, core=(0, o, .8))
        p, q = inner(j0, k0), inner(j1, k0); w = min(abs(p[0]), abs(q[0])); y0, y1 = p[1], q[1]; ribs = 14; X = np.linspace(-max(abs(p[0]), abs(q[0])), max(abs(p[0]), abs(q[0])), ribs * 4 + 1); H = [z + .012 * (i % 4 in (1, 2)) for i in range(len(X))]; q = len(X); self.add([(x, y0, h) for x, h in zip(X, H)] + [(x, y1, h) for x, h in zip(X, H)], [(i, i + 1, q + i + 1, q + i) for i in range(q - 1)], m, core=(0, 0, -5.)); return [f for i, f in enumerate(faces) if i not in gone]
    def fair(self, V, F):
        """Evens out the rounded corners; edges stay, and no point moves further than a few millimetres."""
        a = F.ravel(); b = np.roll(F, -1, axis=1).ravel(); n = len(V)
        def ramp(x, s, e): t = np.clip((x - s) / (e - s), 0, 1); return t * t * (3 - 2 * t)
        c = self.c; f = ramp(V[:, 1], c.nose - .55, c.nose - .2); r = ramp(V[:, 1], c.tail + .55, c.tail + .2); corner = ramp(np.abs(V[:, 0]), .5, .78) * (r + f); strength = .12 + .15 * f + .10 * r + .5 * corner
        e, k = np.unique(np.sort(np.stack([a, b], 1), 1), axis=0, return_counts=True); strength[np.unique(e[k == 1])] = 0; limit = (.0016 + .0016 * f + .001 * r + .009 * corner)[:, None]; v = V.copy()
        for _ in range(7):
            w = 1 / np.maximum(np.linalg.norm(v[a] - v[b], axis=1), .0015); den = np.bincount(a, w, n); avg = np.stack([np.bincount(a, v[b, i] * w, n) for i in range(3)], 1) / np.maximum(den, 1e-10)[:, None]
            v += strength[:, None] * (avg - v); o = v - V; v = V + o * np.minimum(1, limit / np.maximum(np.linalg.norm(o, axis=1)[:, None], 1e-10))
        return v
    # ----- the cabin
    def roof(self, s, u, d=0.): c = self.c; x = curve(s, c.rails) * u; return x, s + curve(s, c.rake) * u * u, curve(s, c.rise) - .030 * u * u - .008 * u ** 6 + d
    def pillar(self, s, t, side, d=0.):
        c = self.c; x, y, z = self.roof(s, 1.); xb = curve(s, c.brow); yb = y + curve(s, c.rake) * (xb / max(x, .28) - 1) * .5; zb = self.height(yb, xb) - .008; k = min(1., max(.035, (z - zb) / .175)); r = min(.070, (xb - x) * .43) * k; dx = 1 - (1 - t) ** 9; bow = r * dx * (1 - t)
        return side * (mix(x, xb, t) + bow + d), mix(y, yb, t) + bow * 2 * curve(s, c.rake) / x, mix(z, zb, t) + min(.036 * k, max(0, (z - zb) * .078)) * dx * (1 - t) + d * .35
    def along(self, a, b, n):
        """Places along the cabin, evenly spread over its outline and not over its length: hatchbacks end steeply."""
        s = np.linspace(a, b, 400); z = np.array([curve(x, self.c.rise) for x in s]); l = np.r_[0, np.cumsum(np.hypot(np.diff(s), np.diff(z)))]; return np.interp(np.linspace(0, l[-1], n + 1), l, s).tolist()
    def cabin(self):
        c = self.c; S = self.along(c.rise[0][0], c.rise[-1][0], 54); T = [0, .03, .08, .16, .28, .45, .65, .84, 1]; U = [-1 - t for t in T[:0:-1]] + seq(-1, 1, 18) + [1 + t for t in T[1:]]; n = len(U)
        V = [self.roof(s, u) if abs(u) <= 1 else self.pillar(s, abs(u) - 1, 1 if u > 0 else -1) for s in S for u in U]; V = [(x * .92, y + .05, z - .08) for x, y, z in V[:n]] + V + [(x * .985, y, z - .06) for x, y, z in V[-n:]]; F = [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(len(S) + 1) for i in range(n - 1)]; self.add(V, F, c.style["paint"])
        v, f = self.lower; self.tree = BVHTree.FromPolygons([tuple(p) for p in v] + V, [tuple(q) for q in f] + [tuple(i + len(v) for i in q) for q in F])
    # ----- places for the things that lie on the skin
    def snap(self, p, d):
        p = Vector(p); q, n, _, _ = self.tree.find_nearest(p, .08)
        if q is None: return tuple(p)
        o = Vector((0, clamp(q.y, self.c.tail + .7, self.c.nose - .7), .6)); n = n if n.dot(q - o) > 0 else -n; return tuple(q + n * d)
    def round(self, e, s):
        """(p, z) on a face: p metres from its middle along the skin, on round the corner to the side."""
        c = self.c; end = c.tail if e < 0 else c.nose
        def path(z):
            k = round(z, 3)
            if (e, k) not in self.paths:
                q = [self.face(e, x, z) for x in seq(0, self.side(end, z), 40)] + [self.wrap(self.side(y, z), y, z) for y in seq(end, end - e * .62, 40)[1:]]; q = np.float64(q); self.paths[e, k] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))], q
            return self.paths[e, k]
        def at(p, z, d):
            l, q = path(z); r = [float(np.interp(abs(p), l, q[:, i])) for i in range(3)]; r[0] *= s * (1 if p >= 0 else -1); return self.snap(r, d)
        return at
    def Z(self, e): c = self.c; return lambda v: c.floor + v * (c.join[e > 0] - c.floor)
    def flat(self, s): return lambda y, z, d: self.snap(self.wrap(s * self.side(y, z), y, z), d)
    def sheet(self, at, a, b, lo, hi, d, mat, nu=10, nv=3, r=0., skirt=True):
        """A piece of the skin between two lines, lifted by d, its ends rounded by r and its edge drawn back to the paint."""
        V = []; U = [mix(a, b, .5 - .5 * cos(pi * i / nu)) if r else mix(a, b, i / nu) for i in range(nu + 1)]
        for u in U:
            l, h = line(u, lo) if isinstance(lo, list) else lo, line(u, hi) if isinstance(hi, list) else hi; k = min(abs(u - a), abs(b - u)); cut = r - sqrt(max(0, r * r - (r - k) ** 2)) if k < r else 0.; cut = min(cut, (h - l) * .495); V.append([(u, mix(l + cut, h - cut, j / nv)) for j in range(nv + 1)])
        v = [at(*q, d) for c in V for q in c]; m = nv + 1; F = [(i * m + j, i * m + j + 1, i * m + m + j + 1, i * m + m + j) for i in range(nu) for j in range(nv)]
        if skirt:
            ring = [i * m for i in range(nu + 1)] + [nu * m + j for j in range(1, m)] + [i * m + nv for i in range(nu - 1, -1, -1)] + [j for j in range(nv - 1, 0, -1)]; flat = [q for c in V for q in c]; k = len(v); mu, mz = np.mean(flat, 0); v += [at(flat[i][0] + .003 * np.sign(flat[i][0] - mu), flat[i][1] + .003 * np.sign(flat[i][1] - mz), -.003) for i in ring]; F += [(ring[i], ring[(i + 1) % len(ring)], k + (i + 1) % len(ring), k + i) for i in range(len(ring))]
        self.add(v, F, mat)
    def seam(self, pts, w, mat="dark"):
        """A thin ribbon along places on the skin: the gap between two panels."""
        p = np.float64(pts); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; p = p[np.r_[True, np.diff(l) > 1e-4]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(2, round(l[-1] / .030)); k = np.linspace(0, l[-1], n + 1); p = np.stack([np.interp(k, l, p[:, i]) for i in range(3)], 1); V = []
        for i, q in enumerate(p):
            g, m, _, _ = self.tree.find_nearest(Vector(q)); t = Vector(p[min(i + 1, n)] - p[max(i - 1, 0)]).normalized(); o = Vector((0, clamp(g.y, self.c.tail + .7, self.c.nose - .7), .6)); m = m if m.dot(g - o) > 0 else -m; x = t.cross(m).normalized() * w / 2; V += [tuple(self.snap(g - x, .0028)), tuple(self.snap(g + x, .0028))]
        self.add(V, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n)], mat)
    def lathe(self, at, prof, n, mat, flip=False, core=None):
        """at(angle, r, depth) turned round for each (depth, r)."""
        V = [at(2 * pi * i / n, r, d) for d, r in prof for i in range(n)]; self.add(V, [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for j in range(len(prof) - 1) for i in range(n)], mat, flip, core)

# ---------- what makes them cars ----------
def glazing(k):
    c = k.c
    for i, (a, b, w) in enumerate(c.screens):
        S = k.along(a, b, 12); U = seq(-1, 1, 16); lo, hi = S[0], S[-1]
        def at(u, s, d, g=1.): e = .030 * abs(u) ** 10; s = mix(lo + e, hi - e, (s - lo) / (hi - lo)); m = (lo + hi) / 2; p = k.roof(m + (s - m) * g, u * w * g); return k.snap(p, d)
        def pane(d, g, mat): n = len(U); k.add([at(u, s, d, g) for s in S for u in U], [(j * n + x, j * n + x + 1, j * n + n + x + 1, j * n + n + x) for j in range(len(S) - 1) for x in range(n - 1)], mat)
        if not i and c.style["glass"] == "front": continue
        if c.style["bed"] and not i:                                             # the rear window of a pick-up stands upright: its edges lie at heights, not along the roof
            z0, z1 = c.rise[0][1] + .13, curve(c.rise[5][0], c.rise) - .10; Q = seq(c.rise[0][0], c.rise[5][0], 80)
            def at(u, t, d): x = u * .72 * c.width[0][1]; z = mix(z0, z1, t); q = min((k.roof(s, clamp(x / curve(s, c.rails), -1, 1)) for s in Q), key=lambda p: abs(p[2] - z)); return k.snap((x, q[1], z), d)
            k.sheet(at, -1, 1, 0, 1, .0035, "gloss", 24, 8, .06); k.sheet(at, -.955, .955, .06, .94, .0065, "glass", 24, 8, .05); continue
        pane(.0035, 1., "gloss"); pane(.0065, .955, "glass")
        if i:                                                                   # wipers, lying at the foot of the glass
            for x0, x1 in ((-.80, -.02), (-.10, .70)):
                p = [k.snap(k.roof(hi - .055 - .05 * sin(pi * t), mix(x0, x1, t)), .016) for t in seq(0, 1, 8)]; k.add([(x, y + e, z + h) for x, y, z in p for e, h in ((-.008, 0), (0, .010), (.008, 0))], [(3 * j + a, 3 * j + a + 1, 3 * j + a + 4, 3 * j + a + 3) for j in range(8) for a in (0, 1)], "dark")
    a, b = c.side; van = c.style["glass"] != "all"; a = c.doors[1] + .05 if van else a; S = k.along(a, b, 34)
    for s in (-1, 1):
        def at(y, t, d):
            u = (y - a) / (b - a); t0 = .13 + .22 * (1 - u) ** 7 + .10 * u ** 9; t1 = .895 - .16 * (1 - u) ** 7 - .03 * u ** 9; return k.pillar(mix(a, b, u), mix(t0, t1, t), s, d)
        def pane(y0, y1, t0, t1, d, mat, nv=5): Y = [y0] + [y for y in S if y0 + .008 < y < y1 - .008] + [y1]; T = seq(t0, t1, nv); n = len(T); k.add([at(y, t, d) for y in Y for t in T], [(i * n + j, i * n + j + 1, i * n + n + j + 1, i * n + n + j) for i in range(len(Y) - 1) for j in range(n - 1)], mat)
        pane(a, b, -.05, 1.05, .0055, "gloss"); cuts = [(p - w / 2, p + w / 2) for p, w in (() if van else c.pillars[::-1])]; e = [a + .022] + [x for q in cuts for x in q] + [b - .030]
        for y0, y1 in zip(e[::2], e[1::2]): pane(y0, y1, .035, .965, .0085, "glass")
        pane(a + .01, b - .012, .985, 1.055, .0105, "chrome", 1)                # the bright strip below the windows
def rear_door(k, K, up, ax, R, r, low, f):
    c = k.c; B = lambda y: curve(y, c.waist); turn = [(ax + (R + .055) * sin(t), c.r + (R + .055) * cos(t)) for t in seq(1.45, .72, 7)]
    if r - .02 > ax + R + .10: turn = [(r, low)]
    k.seam(K([(turn[0][0] + .01, low)] + turn + [(r - .02, B(r) - .06), (r - .05, B(r))]) + up(r - .05), .0065); k.seam(K([(y, low) for y in seq(turn[0][0] + .01, f + .02, 20)]), .0065)
def doors(k):
    c = k.c; f, m, r = c.doors; low = c.floor + .125; R = c.r + .032; ax = c.axles[0]
    for s in (-1, 1):
        side = k.flat(s)
        def up(y):
            """From the waist over the shoulder to the glass."""
            q = [(x * s, y, z) for x, z in (k.top(y, a) for a in seq(1, .70, 8)) if x > curve(y, c.brow) + .004]; return q + [k.pillar(y, t, s) for t in (.99, .95, .91)]
        B = lambda y: curve(y, c.waist); K = lambda pts: [side(y, z, 0) for y, z in pts]
        ahead = c.axles[1]; fl = f + .02; lead = [(f + .02, low), (f + .025, low + .20), (f + .01, B(f) - .10), (f - .01, B(f))]
        if f + .03 > ahead - R - .05: turn = [(ahead - (R + .055) * sin(t), c.r + (R + .055) * cos(t)) for t in seq(1.45, 1.45 if f < ahead - R else .55, 8)]; turn = [q for q in turn if q[0] < f - .01] or turn[:1]; fl = turn[0][0] - .01; lead = [(fl, low)] + turn + [(f + .005, max(turn[-1][1] + .12, B(f) - .10)), (f - .01, B(f))]
        k.seam(K(lead) + up(f - .01), .0065)
        k.seam(K([(m, low), (m, B(m))]) + up(m), .0065)
        if c.style["two"] or c.style["glass"] != "all": k.seam(K([(y, low) for y in seq(m, fl, 16)]), .0065)
        else: rear_door(k, K, up, ax, R, r, low, fl - .02)
        for y0 in (m + .13,) if c.style["two"] or c.style["glass"] != "all" else (m + .13, r + .10):                                           # handles: a shaded hollow and a bar across it
            z = B(y0) - .055; k.sheet(side, y0 - .012, y0 + .165, z - .026, z + .020, .0022, "dark", 8, 2, .022, False)
            V = []; n = 9
            for i in range(n): t = i / (n - 1); h = .030 * sin(pi * t) ** .45 + .001; y = y0 + .155 * t; V += [side(y, z - .010, h * .55), side(y, z - .007, h), side(y, z + .008, h), side(y, z + .012, h * .55)]
            k.add(V, [(4 * i + j, 4 * i + j + 1, 4 * i + j + 5, 4 * i + j + 4) for i in range(n - 1) for j in range(3)], "dark" if c.style["glass"] != "all" else c.style["paint"])
    if c.style["two"]: r = m
    y, z = c.axles[0] + .02, curve(c.axles[0], c.waist) - .02; side = k.flat(-1); q = [side(y + .075 * cos(t), z - .02 + .065 * sin(t), 0) for t in seq(0, 2 * pi, 28)]; k.seam(q, .005)
def bonnet(k):
    c = k.c; ax = c.axles[1]; w = lambda y: (curve(y, c.width) - curve(y, c.roll)) * 1.02; a, b = c.screens[1][1] + .02, c.nose - .10
    for s in (-1, 1): k.seam([k.wrap(s * w(y), y, k.height(y, w(y))) for y in seq(a, b, 18)], .006)
    k.seam([k.wrap(x, b, k.height(b, x)) for x in seq(-w(b), w(b), 24)], .006)
def mirrors(k):
    c = k.c; s0 = c.side[1] - .10; x, y, z = k.pillar(s0, .97, 1); x += .115; z += .055; y -= .03; w, h = .098, .066
    def at(a, r, d): X = np.sign(cos(a)) * abs(cos(a)) ** .72 * w * r; Z = np.sign(sin(a)) * abs(sin(a)) ** .76 * h * r; return x + X, y + d - .20 * X, z + Z + .06 * X
    q = SimpleNamespace(add=k.both); prof = [(-.050, .93), (-.044, 1.), (-.01, 1.), (.030, .93), (.062, .77), (.085, .50), (.094, .02)]; n = 22; core = (x, y, z)
    def ring(prof, mat, core): V = [at(2 * pi * i / n, r, d) for d, r in prof for i in range(n)]; q.add(V, [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for j in range(len(prof) - 1) for i in range(n)], mat, core=core)
    ring(prof, "dark" if c.style["rim"] == "steel" else c.style["paint"], core); ring([(-.050, .93), (-.043, .87)], "dark", (x, y + .3, z)); ring([(-.043, .87), (-.043, .01)], "chrome", (x, y + .3, z))
    p = k.pillar(s0, 1.0, 1); a = np.float64(p) + (-.02, -.01, -.02); b = np.float64((x - .055, y + .01, z - .045)); V = []
    for m, e in ((a, .045), (b, .032)): V += [m + (0, e, .016), m + (0, e, -.016), m + (0, -e, -.016), m + (0, -e, .016)]
    q.add(V, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "dark", core=(a + b) / 2)
def plate(k, e, z):
    w, h = .262, .058; s = k.round(e, 1); y = max(e * s(x, z + b, 0)[1] for x in (-w, 0, w) for b in (-h, h)) * e
    o = 0 if e < 0 else getattr(k, "bumper", .016 if k.c.style["front"] in ("tall", "box") else 0)
    for g, d, m in ((1.06, .006 + o, "dark"), (1., .010 + o, "plate")): k.add([(a * w * g, y + e * d, z + b * h * g) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(0, 1, 2, 3)], m)
def lamp(k, e, p, parts):
    """A lamp under one cover. parts: (material, from, to, low, high, lift, ends rounded by)."""
    for s in (-1, 1):
        at = k.round(e, s)
        for mat, a, b, lo, hi, d, r in parts: k.sheet(at, a, b, lo, hi, d, {"turn": "right" if s > 0 else "left"}.get(mat, mat), 12, 3, r)
def grille(k, a, lo, hi, bars, mat="gloss", frame="gloss", r=.03):
    """An opening in the middle of the front with bars across it."""
    at = k.round(1, 1); up = [(-a, hi[1]), (-a * .6, mix(hi[0], hi[1], .3)), (0, hi[0]), (a * .6, mix(hi[0], hi[1], .3)), (a, hi[1])]; dn = [(-a, lo[1]), (0, lo[0]), (a, lo[1])]
    k.sheet(at, -a - .014, a + .014, [(x * (1 + .014 / a), z - .012) for x, z in dn], [(x * (1 + .014 / a), z + .012) for x, z in up], .006, frame, 24, 2, r); k.sheet(at, -a, a, dn, up, .0085, "dark", 24, 3, r)
    for i in range(bars):
        t = (i + 1) / (bars + 1); z = [(x, mix(line(x, dn), line(x, up), t)) for x in seq(-a, a, 12)]; k.sheet(at, -a * .965, a * .965, [(x, y - .006) for x, y in z], [(x, y + .006) for x, y in z], .0155, mat, 20, 1)
def sill(k, h, mat, lift=.010):
    c = k.c; R = c.r + .032
    for s in (-1, 1): k.sheet(k.flat(s), c.axles[0] + R + .030, c.axles[1] - R - .030, c.floor + .003, c.floor + h, lift, mat, 22, 3)
def valance(k, rear, front):
    """The unpainted lower edge of both bumpers, from wheel to wheel."""
    c = k.c; R = c.r + .034
    for e, h, ax in ((-1, rear, c.axles[0]), (1, front, c.axles[1])):
        end = c.tail if e < 0 else c.nose; lo = max(k.base(end), c.floor) + .004; at = k.round(e, 1); a = next((p for p in seq(.4, 2.2, 180) if abs(at(p, (lo + h) / 2, 0)[1] - ax) < R + .012), 1.); k.sheet(k.round(e, 1), -a, a, lo, h, .010, "dark", 44, 3, .02)
def cladding(k):
    """Unpainted edges round the wheels, as on cars that are meant to look rugged."""
    c = k.c; R = c.r + .034
    for s in (-1, 1):
        side = k.flat(s)
        for ax in c.axles:
            path = [(ax - R - .004, z, 1, 0) for z in seq(k.base(ax - R) + .01, c.r - .02, 4)[:-1]] + [(ax + R * sin(t), c.r + R * cos(t), sin(t), cos(t)) for t in seq(-pi / 2, pi / 2, 26)] + [(ax + R + .004, z, 1, 0) for z in seq(c.r - .02, k.base(ax + R) + .01, 4)[1:]]; path = [(y, z, -1 if i < 4 else a, 0 if i < 4 else b) for i, (y, z, a, b) in enumerate(path)]
            prof = ((0, -.004), (.001, .012), (.050, .013), (.060, -.003)); V = [side(y + a * w, z + b * w, d) for y, z, a, b in path for w, d in prof]; n = len(prof); k.add(V, [(i * n + j, i * n + j + 1, i * n + n + j + 1, i * n + n + j) for i in range(len(path) - 1) for j in range(n - 1)], "dark")
def spoiler(k):
    s0, reach = k.c.spoiler; U = seq(-.97, .97, 16); prof = ((.10, -.012), (.05, .006), (0, .012), (-reach * .6, .006), (-reach, -.012), (-reach + .012, -.030), (-.02, -.045)); n = len(U); z0 = curve(s0 + .10, k.c.rise); V = []
    for dy, dz in prof:
        for u in U: x, y, z = k.roof(s0 + .10, u); base = k.roof(s0 + max(dy, 0), u); V.append((x * (1 - .02 * (dy < -.05)), y - .10 + dy + .05 * u * u * (dy < 0), (base[2] if dy >= 0 else z - .035 * (1 - dy / reach)) + dz))
    k.add(V, [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(len(prof) - 1) for i in range(n - 1)], k.c.style["paint"], core=(0, s0, z0 - .06)); m = len(prof); [k.add([V[j * n + i] for j in range(m)] + [tuple(np.mean([V[j * n + i] for j in range(m)], 0))], [(j, (j + 1) % m, m) for j in range(m)], k.c.style["paint"], core=(0, s0, z0)) for i in (0, n - 1)]
    k.add([(x, y - .004, z) for x, y, z in (V[5 * n + i] for i in range(5, n - 5))] + [(x, y - .008, z + .012) for x, y, z in (V[5 * n + i] for i in range(5, n - 5))], [(i, i + 1, n - 10 + i + 1, n - 10 + i) for i in range(n - 11)], "tail")
def lid(k, low, high, g=.60):
    """The gaps of the boot lid, and the one above the bumper."""
    c = k.c; at = k.round(-1, 1); end = curve(c.tail, c.width) + .26
    for s in (-1, 1): r = k.round(-1, s); k.seam([r(g + .02 * (z - low), z, 0) for z in seq(low, high, 8)], .0065); k.seam([r(p, low - .004, 0) for p in seq(g, end, 12)], .0065)
    k.seam([at(p, low, 0) for p in seq(-g, g, 24)], .0065)
    if c.style["end"] in ("saloon", "notch"):
        a, b = c.tail + .03, c.rise[0][0] + .12; w = lambda y: (curve(y, c.width) - curve(y, c.roll)) * .97
        for s in (-1, 1): k.seam([k.wrap(s * w(y), y, k.height(y, w(y))) for y in seq(a, b, 8)], .006)
def rails(k):
    for s in (-1, 1):
        p = [np.float64(k.roof(y, .93 * s)) + (0, 0, .034 * min(1, 9 * min(t, 1 - t)) + .002) for t, y in ((t, mix(k.c.rise[0][0] + .32, k.c.screens[1][0] - .10, t)) for t in seq(0, 1, 18))]; V = [q + d for q in p for d in ((-.014, 0, -.012), (-.011, 0, .010), (.011, 0, .010), (.014, 0, -.012))]; k.add(V, [(4 * i + j, 4 * i + (j + 1) % 4, 4 * i + 4 + (j + 1) % 4, 4 * i + 4 + j) for i in range(18) for j in range(4)], "silver", core=(p[9][0], 0, 1.2))
# ---------- faces, tails and wheels ----------
def shelf(k, e):
    """Draws pieces of a lamp or grille with places in the scale of a car 1.836 m wide and heights from the sill (0) to the edge of the bonnet or boot (1)."""
    q = k.c.scale; Z = k.Z(e); f = lambda h: [(a * q, Z(v)) for a, v in h] if isinstance(h, (list, tuple)) else Z(h); return q, Z, lambda parts: lamp(k, e, 0, [(m, a * q, b * q, f(lo), f(hi), d, r) for m, a, b, lo, hi, d, r in parts])
def opening(k, a, lo, hi, bars, mat="gloss", frame="gloss", r=.03): q = k.c.scale; Z = k.Z(1); grille(k, a * q, tuple(map(Z, lo)), tuple(map(Z, hi)), bars, mat, frame, r)
def disc(k, e, p, v, r, parts):
    """Round lamps: rings on the skin, (material, radius, lift)."""
    q = k.c.scale; z = k.Z(e)(v)
    for s in (-1, 1):
        at = k.round(e, s)
        for mat, h, d in parts: h *= r; k.sheet(at, p * q - h, p * q + h, z - h, z + h, d, {"turn": "right" if s > 0 else "left"}.get(mat, mat), 16, 4, h)
def face_slim(k):
    _, _, l = shelf(k, 1); opening(k, .40, (.80, .829), (.966, .935), 2, "chrome"); opening(k, .56, (.185, .229), (.524, .448), 4)
    l([("gloss", .425, 1.06, [(.425, .813), (.80, .802), (1.06, .943)], [(.425, .958), (.80, 1.03), (1.06, 1.05)], .006, .012), ("lens", .437, 1.045, [(.437, .830), (.80, .821), (1.045, .956)], [(.437, .943), (.80, 1.013), (1.045, 1.034)], .009, .01), ("white", .445, .99, [(.445, .829), (.80, .821), (.99, .909)], [(.445, .844), (.80, .838), (.99, .928)], .0115, 0), ("head", .55, .67, .844, .981, .0125, .034), ("turn", .83, 1.0, [(.83, .905), (1.0, .966)], [(.83, .943), (1.0, .996)], .0125, .006),
        ("gloss", .69, .775, .20, .552, .006, .02), ("dark", .70, .765, .223, .53, .009, .016)]); return .648
def face_almond(k):
    _, _, l = shelf(k, 1); opening(k, .36, (.819, .836), (.922, .905), 1, "chrome"); opening(k, .50, (.172, .216), (.526, .457), 5)
    l([("gloss", .40, .95, [(.40, .819), (.66, .771), (.95, .922)], [(.40, .95), (.72, 1.033), (.95, 1.053)], .006, .03), ("lens", .412, .936, [(.412, .836), (.66, .79), (.936, .933)], [(.412, .933), (.72, 1.016), (.936, 1.038)], .009, .027), ("head", .50, .625, .828, .971, .0125, .036), ("white", .44, .87, [(.44, .836), (.66, .795), (.87, .895)], [(.44, .85), (.66, .81), (.87, .912)], .0125, 0), ("turn", .70, .86, [(.70, .905), (.86, .95)], [(.70, .96), (.86, .995)], .0125, .012),
        ("gloss", .60, .76, .259, .448, .006, .045), ("dark", .608, .752, .272, .434, .009, .04), ("lens", .645, .715, .295, .412, .012, .032)]); return .655
def face_split(k):
    _, _, l = shelf(k, 1); opening(k, .42, (.659, .69), (.953, .907), 3, "chrome", r=.045); opening(k, .55, (.186, .209), (.395, .357), 3)
    l([("gloss", .47, 1.04, [(.47, .868), (.80, .864), (1.04, .938)], [(.47, .946), (.80, .984), (1.04, 1.009)], .006, .012), ("white", .48, .80, .907, .932, .0095, .006), ("turn", .83, 1.02, [(.83, .91), (1.02, .957)], [(.83, .941), (1.02, .984)], .0095, .006), ("gloss", .56, .90, [(.56, .574), (.90, .597)], [(.56, .775), (.90, .79)], .006, .035), ("lens", .572, .888, [(.572, .592), (.888, .614)], [(.572, .758), (.888, .774)], .009, .030), ("head", .665, .80, .614, .753, .0125, .042)]); return .51
def face_closed(k):
    _, _, l = shelf(k, 1); opening(k, .54, (.16, .19), (.36, .32), 2); at = k.round(1, 1); q = k.c.scale; Z = k.Z(1); k.sheet(at, -.60 * q, .60 * q, Z(.925), Z(.950), .006, "gloss", 24, 1); k.sheet(at, -.60 * q, .60 * q, Z(.931), Z(.944), .009, "white", 24, 1)
    l([("gloss", .52, 1.05, [(.52, .845), (.80, .835), (1.05, .925)], [(.52, .962), (.80, 1.0), (1.05, 1.025)], .006, .018), ("lens", .532, 1.036, [(.532, .860), (.80, .850), (1.036, .937)], [(.532, .948), (.80, .986), (1.036, 1.01)], .009, .015), ("head", .60, .71, .862, .955, .0125, .025), ("head", .73, .82, .868, .965, .0125, .025), ("turn", .85, 1.0, [(.85, .915), (1.0, .950)], [(.85, .950), (1.0, .985)], .0125, .006), ("dark", .70, .82, .20, .46, .008, .02)]); return .60
def face_wide(k):
    _, _, l = shelf(k, 1); opening(k, .46, (.50, .55), (.955, .905), 5, "dark", "chrome", .05); opening(k, .50, (.17, .20), (.36, .33), 2)
    l([("gloss", .52, 1.04, [(.52, .80), (.80, .79), (1.04, .92)], [(.52, .955), (.80, 1.01), (1.04, 1.035)], .006, .016), ("lens", .533, 1.026, [(.533, .817), (.80, .807), (1.026, .933)], [(.533, .94), (.80, .994), (1.026, 1.019)], .009, .013), ("head", .585, .69, .825, .945, .0125, .028), ("head", .715, .81, .83, .955, .0125, .028), ("white", .54, .99, [(.54, .945), (.80, .985), (.99, 1.0)], [(.54, .955), (.80, .998), (.99, 1.012)], .0125, 0), ("turn", .84, 1.0, [(.84, .885), (1.0, .945)], [(.84, .925), (1.0, .972)], .0125, .006),
        ("gloss", .62, .86, [(.62, .24), (.86, .27)], [(.62, .47), (.86, .44)], .006, .025), ("dark", .632, .848, [(.632, .26), (.848, .288)], [(.632, .45), (.848, .422)], .009, .02)]); return .43
def face_crest(k):
    _, _, l = shelf(k, 1); opening(k, .33, (.53, .57), (.975, .93), 9, "chrome", "chrome", .05); opening(k, .60, (.17, .22), (.42, .37), 3)
    l([("gloss", .46, 1.05, [(.46, .82), (.80, .80), (1.05, .935)], [(.46, .965), (.80, 1.015), (1.05, 1.04)], .006, .016), ("lens", .472, 1.036, [(.472, .836), (.80, .816), (1.036, .947)], [(.472, .95), (.80, 1.0), (1.036, 1.025)], .009, .013), ("head", .54, .65, .835, .962, .0125, .03), ("head", .69, .79, .832, .965, .0125, .03), ("white", .48, .90, [(.48, .827), (.80, .812), (.90, .855)], [(.48, .841), (.80, .827), (.90, .870)], .0125, 0), ("turn", .83, 1.01, [(.83, .895), (1.01, .955)], [(.83, .935), (1.01, .985)], .0125, .006), ("chrome", .66, .88, .30, .325, .009, .006)]); return .475
def face_blade(k):
    _, _, l = shelf(k, 1); opening(k, .62, (.18, .24), (.60, .50), 6, "gloss", "gloss", .06); opening(k, .34, (.85, .862), (.915, .902), 0)
    l([("gloss", .50, 1.06, [(.50, .80), (.78, .815), (1.06, .945)], [(.50, .905), (.80, .985), (1.06, 1.03)], .006, .010), ("lens", .515, 1.045, [(.515, .816), (.78, .832), (1.045, .955)], [(.515, .892), (.80, .97), (1.045, 1.016)], .009, .008), ("head", .59, .68, .828, .915, .0125, .022), ("head", .70, .79, .838, .935, .0125, .022), ("turn", .83, 1.0, [(.83, .89), (1.0, .95)], [(.83, .925), (1.0, .98)], .0125, .006), ("white", .74, .765, .26, .62, .009, .01)]); return .695
def face_twin(k):
    _, _, l = shelf(k, 1); opening(k, .44, (.62, .65), (.80, .77), 2, "gloss"); opening(k, .52, (.18, .21), (.40, .36), 3)
    l([("gloss", .40, 1.03, [(.40, .90), (.80, .905), (1.03, .945)], [(.40, .965), (.80, .995), (1.03, 1.015)], .006, .010), ("white", .42, .82, .925, .948, .0095, .006), ("turn", .85, 1.0, .945, .972, .0095, .006)]); disc(k, 1, .68, .70, .078, (("gloss", 1.18, .006), ("chrome", 1.0, .009), ("lens", .90, .011), ("head", .62, .014))); return .52
def face_round(k):
    _, _, l = shelf(k, 1); opening(k, .36, (.60, .63), (.80, .77), 4, "chrome", "chrome", .04); opening(k, .56, (.17, .20), (.36, .33), 2); r = min(.098, .15 * (k.c.join[1] - k.c.floor) * 1.2)
    disc(k, 1, .635, .815, r, (("chrome", 1.10, .008), ("lens", .97, .013), ("head", .66, .017))); disc(k, 1, .665, .50, .045, (("chrome", 1.15, .006), ("turn", .95, .010))); return .475
def face_box(k):
    _, _, l = shelf(k, 1); opening(k, .43, (.66, .66), (.95, .95), 5, "chrome", "dark", .012); l([("gloss", .46, .955, .655, .955, .006, .012), ("lens", .474, .745, .675, .935, .010, .012), ("head", .53, .69, .71, .90, .0135, .05), ("turn", .775, .94, .675, .935, .010, .010)]); at = k.round(1, 1); q = k.c.scale; Z = k.Z(1); k.sheet(at, -1.12 * q, 1.12 * q, Z(.33), Z(.55), .022, "dark", 40, 3, .02); return .44
def face_grid(k):
    _, _, l = shelf(k, 1); opening(k, .54, (.52, .54), (.945, .925), 3, "silver", "gloss", .03); opening(k, .56, (.17, .18), (.36, .35), 2)
    l([("gloss", .60, .99, [(.60, .66), (.99, .68)], [(.60, .945), (.99, .985)], .006, .018), ("lens", .613, .977, [(.613, .678), (.977, .697)], [(.613, .927), (.977, .967)], .010, .015), ("white", .62, .64, .69, .915, .0135, .004), ("head", .665, .81, .70, .79, .0135, .02), ("head", .665, .81, .82, .91, .0135, .02), ("turn", .84, .965, .74, .92, .0135, .008)]); return .43
def face_tall(k):
    _, _, l = shelf(k, 1); opening(k, .46, (.64, .66), (.86, .83), 2, "dark", "dark", .03); at = k.round(1, 1); q = k.c.scale; Z = k.Z(1); k.sheet(at, -1.12 * q, 1.12 * q, Z(.10), Z(.50), .012, "dark", 40, 4, .03)
    l([("gloss", .56, .98, [(.56, .61), (.98, .75)], [(.56, .83), (.80, 1.0), (.98, 1.04)], .006, .03), ("lens", .573, .966, [(.573, .63), (.966, .765)], [(.573, .815), (.80, .98), (.966, 1.02)], .010, .027), ("head", .625, .765, .675, .82, .0135, .045), ("white", .60, .64, .655, .80, .0135, .006), ("turn", .82, .94, [(.82, .80), (.94, .83)], [(.82, .93), (.94, .965)], .0135, .010), ("gloss", .66, .84, .24, .37, .016, .03), ("lens", .68, .80, .26, .35, .019, .025)]); return .42
def tail_bar(k):
    _, _, l = shelf(k, -1); l([("gloss", .40, 1.12, [(.40, .824), (1.12, .858)], [(.40, .942), (.85, .973), (1.12, .969)], .006, .015), ("tail", .41, 1.11, [(.41, .836), (1.11, .869)], [(.41, .931), (.85, .962), (1.11, .958)], .009, .012), ("turn", .62, .84, [(.62, .851), (.84, .861)], [(.62, .88), (.84, .889)], .0115, .006), ("back", .45, .58, .85, .877, .0115, .006)]); return .75, .655
def tail_upright(k):
    _, _, l = shelf(k, -1); l([("gloss", .56, 1.0, [(.56, .73), (.80, .69), (1.0, .757)], [(.56, .941), (.80, .983), (1.0, .974)], .006, .03), ("tail", .57, .988, [(.57, .743), (.80, .704), (.988, .767)], [(.57, .929), (.80, .97), (.988, .962)], .009, .026), ("turn", .62, .80, .851, .891, .0115, .012), ("back", .62, .78, .763, .803, .0115, .012)]); return .75, .572
def tail_tee(k):
    q, Z, l = shelf(k, -1); l([("gloss", .42, 1.12, [(.42, .854), (.80, .803), (1.12, .854)], [(.42, .943), (.80, .972), (1.12, .968)], .006, .02), ("tail", .43, 1.108, [(.43, .864), (.80, .814), (1.108, .864)], [(.43, .932), (.80, .961), (1.108, .957)], .009, .017), ("turn", .62, .84, .873, .901, .0115, .008), ("back", .62, .80, .832, .855, .0115, .008)]); k.sheet(k.round(-1, 1), -.42 * q, .42 * q, Z(.888), Z(.908), .008, "gloss", 20, 1); return .733, .60
def tail_led(k):
    q, Z, l = shelf(k, -1); at = k.round(-1, 1); k.sheet(at, -1.10 * q, 1.10 * q, Z(.845), Z(.945), .006, "gloss", 48, 2, .02); k.sheet(at, -.60 * q, .60 * q, Z(.887), Z(.907), .009, "tail", 24, 1); l([("tail", .60, 1.09, [(.60, .887), (.72, .860), (1.09, .872)], [(.60, .907), (.72, .932), (1.09, .932)], .009, .010), ("turn", .74, .95, .868, .882, .0115, .004), ("back", .64, .72, .868, .882, .0115, .004)]); return .72, .62
def tail_block(k):
    _, _, l = shelf(k, -1); l([("gloss", .50, .985, .72, .95, .006, .012), ("tail", .512, .735, .735, .935, .010, .010), ("back", .60, .72, .755, .825, .0125, .006), ("turn", .75, .972, .735, .82, .010, .008), ("tail", .75, .972, .83, .935, .010, .008)]); return .80, .60
def tail_stack(k):
    _, _, l = shelf(k, -1); l([("gloss", .735, .985, .52, .985, .006, .025), ("tail", .748, .972, .785, .97, .010, .02), ("turn", .748, .972, .685, .775, .010, .008), ("back", .748, .972, .605, .675, .010, .008), ("tail", .748, .972, .537, .597, .010, .010)]); return .70, .50
def tail_round(k):
    q, Z, l = shelf(k, -1); disc(k, -1, .665, .79, .085, (("chrome", 1.10, .007), ("tail", .98, .011), ("turn", .50, .015))); disc(k, -1, .675, .52, .045, (("chrome", 1.12, .006), ("back", .95, .010))); return .75, .60
def tail_tower(k):
    _, _, l = shelf(k, -1); l([("gloss", .80, .985, .44, .985, .006, .02), ("tail", .812, .973, .74, .97, .010, .015), ("turn", .812, .973, .62, .73, .010, .008), ("back", .812, .973, .53, .61, .010, .008), ("tail", .812, .973, .455, .52, .010, .010)]); return .52, .36
def dress(k):
    """Everything a car wears according to its kind."""
    c = k.c; o = c.style; q = c.scale; front = globals()["face_" + o["front"]](k); plate_z, low = globals()["tail_" + o["rear"]](k); zf, zr = k.Z(1), k.Z(-1); at = k.round(-1, 1); van = o["glass"] != "all"
    if o["bed"]: low, plate_z = .46, .62
    if o["front"] not in ("tall",): valance(k, zr(.10 if not o["clad"] else .24), zf(.13 if not o["clad"] else .17))
    else: valance(k, zr(.16), zf(.10))
    if not van and not o["clad"]: k.sheet(at, -.58 * q, .58 * q, zr(.11), zr(.245), .008, "dark", 22, 3, .03)
    lamp(k, -1, 0, [("reflector", .66 * q, .84 * q, zr(.325), zr(.355), .012, .006)])
    if o["clad"]: [k.sheet(k.round(e, 1), -.42 * q, .42 * q, z(.07), z(.125), .019, "silver", 20, 1, .012) for e, z in ((1, zf), (-1, zr))]; cladding(k)
    plate(k, 1, zf(front)); plate(k, -1, zr(plate_z)); sill(k, o["sill"], "dark", .014 if o["clad"] else .010)
    if van:
        k.seam([at(0, z, 0) for z in seq(zr(.22), zr(1.), 14)] + [k.roof(s, 0.) for s in k.along(c.rise[0][0], c.rise[0][0] + (c.rise[5][0] - c.rise[0][0]) * .12, 12)], .008)
        for s in (-1, 1): r = k.round(-1, s); k.seam([r(.77 * q, z, 0) for z in seq(zr(.22), zr(1.), 12)], .0065); van_side(k, s)
        k.seam([at(p, zr(.215), 0) for p in seq(-.77 * q, .77 * q, 24)], .0065); k.sheet(at, .05, .16, zr(.80), zr(.84), .02, "dark", 6, 1, .012)
    else: lid(k, zr(low), zr(.995), .60 * q)
    if o["spoiler"]: spoiler(k)
    if o["rails"]: rails(k)
    if o["roof"]:                                                                # a roof in another colour than the rest
        S = k.along(c.screens[0][1] + .02, c.screens[1][0] - .01, 24); U = seq(-.985, .985, 16); n = len(U); k.add([k.snap(k.roof(s, u), .003) for s in S for u in U], [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(24) for i in range(n - 1)], o["roof"])
    for x in o["extra"]: globals()["extra_" + x](k)
def box(k, lo, hi, mat, r=.012):
    """A block with softened edges."""
    lo, hi = np.float64(lo), np.float64(hi); V = []; F = []; r = min(r, .45 * float((hi - lo).min()))
    for z, i in ((lo[2], r), (lo[2] + r, 0), (hi[2] - r, 0), (hi[2], r)): V += [(lo[0] + i, lo[1] + r, z), (lo[0] + r, lo[1] + i, z), (hi[0] - r, lo[1] + i, z), (hi[0] - i, lo[1] + r, z), (hi[0] - i, hi[1] - r, z), (hi[0] - r, hi[1] - i, z), (lo[0] + r, hi[1] - i, z), (lo[0] + i, hi[1] - r, z)]
    for j in range(3): F += [(j * 8 + i, j * 8 + (i + 1) % 8, j * 8 + 8 + (i + 1) % 8, j * 8 + 8 + i) for i in range(8)]
    k.add(V, F + [tuple(range(7, -1, -1)), tuple(range(24, 32))], mat, core=(lo + hi) / 2)
def extra_sign(k): s = k.c.pillars[0][0] + .10; z = curve(s, k.c.rise); box(k, (-.27, s - .07, z - .02), (.27, s + .07, z + .045), "dark"); box(k, (-.25, s - .055, z + .04), (.25, s + .055, z + .135), "white", .03)
def extra_lightbar(k):
    s = k.c.screens[1][0] - .30; z = curve(s, k.c.rise); w = curve(s, k.c.rails) * .92; box(k, (-w, s - .10, z - .01), (w, s + .10, z + .035), "dark"); box(k, (-w, s - .13, z + .03), (-.14, s + .13, z + .115), "blue", .03); box(k, (.14, s - .13, z + .03), (w, s + .13, z + .115), "blue", .03); box(k, (-.135, s - .12, z + .03), (.135, s + .12, z + .105), "white", .02)
def extra_band(k):
    c = k.c; R = c.r + .08
    for s in (-1, 1): k.sheet(k.flat(s), c.axles[0] + R, c.axles[1] - R, curve(0, c.waist) - .30, curve(0, c.waist) - .13, .0018, "blue", 24, 2, 0, False)
def extra_stripe(k):
    c = k.c; R = c.r + .08; z = curve(0, c.waist)
    for s in (-1, 1):
        k.sheet(k.flat(s), c.axles[0] + R, c.axles[1] - R, z - .34, z - .12, .0018, "red", 30, 2, 0, False); at = lambda y, t, d: k.pillar(y, t, s, d); k.sheet(at, c.rise[0][0] + .5, c.doors[1] - .25, .30, .42, .0018, "red", 24, 2, 0, False)
        k.sheet(at, c.rise[0][0] + 1.0, c.rise[0][0] + 1.5, .55, .80, .004, "gloss", 8, 3, 0)
def extra_spare(k): c = k.c; z = mix(c.waist[0][1], c.floor, .25); r = c.r * .92; q = Vector(k.round(-1, 1)(0, z, 0)); at = lambda a, h, d: (h * cos(a), q.y - d, z + h * sin(a)); k.lathe(at, [(-.02, r * .97), (.02, r), (.17, r), (.20, r * .95), (.215, r * .82), (.215, .001)], 40, "dark", core=(0, 0, z)); k.lathe(at, [(.216, r * .62), (.226, r * .58), (.226, .001)], 32, "rim", core=(0, 0, z))
def van_side(k, s):
    """Windows in a row, or the seams of a load door and its rail."""
    c = k.c; at = lambda y, t, d: k.pillar(y, t, s, d); a = c.rise[0][0] + .22; b = c.doors[1] - .06; low = c.floor + .14; side = k.flat(s); B = lambda y: curve(y, c.waist)
    if c.style["glass"] == "row":
        n = max(2, round((b - a) / 1.05)); w = (b - a) / n; k.sheet(at, a, b, .28, .87, .0055, "gloss", 40, 4, .03)
        for i in range(n): k.sheet(at, a + i * w + .03, a + i * w + w - .03, .32, .845, .0085, "glass", 10, 4, .025)
    d1 = c.doors[1]; d0 = d1 - (1.05 if c.style["L"] < 5.2 else 1.25)
    if s > 0 or c.style["glass"] == "front": k.seam([side(d0, z, 0) for z in seq(low, B(d0), 10)] + [at(d0, t, 0) for t in seq(.98, .08, 14)] + [at(y, .08, 0) for y in seq(d0, d1, 10)[1:]] + [at(d1, t, 0) for t in seq(.08, .98, 14)[1:]] + [side(d1, z, 0) for z in seq(B(d1), low, 10)] + [side(y, low, 0) for y in seq(d1, d0, 10)[1:]], .0075); k.sheet(side, max(d0 - 1.05, c.axles[0] - .5), d0, B(d0) - .115, B(d0) - .085, .006, "dark", 14, 1); k.sheet(side, d1 - .22, d1 - .05, B(d1) - .20, B(d1) - .165, .02, "dark", 6, 1, .01)
    k.sheet(side, c.axles[0] + c.r + .10, c.axles[1] - c.r - .10, c.floor + .235, c.floor + .305, .014, "dark", 26, 2, .01)
RIMS = dict(five=(5, ((-.17, .013), (.17, .013))), eight=(8, ((0, .020),)), wide=(5, ((0, .044),)), ten=(10, ((0, .013),)), turbine=(7, ((-.10, .012), (.16, .012))), six=(6, ((0, .034),)))
def wheel(r, w, rim, side=None):
    """One wheel round its own middle, its outer side at +x: tyre, rim with its spokes, brake disc."""
    R = r * (.70 if r < .36 else .69) if rim not in ("steel", "six", "heavy") else r * (.64 if rim != "heavy" else .60); q = Skin(dict(tail=-2., nose=2.)); at = lambda a, h, d: (d, h * cos(a), h * sin(a)); n = 40; out = (-9., 0, 0); f = w - .008
    q.lathe(at, [(-w * .80, R), (-w, r - .045), (-w * .90, r - .010), (-w * .72, r - .001), (w * .72, r - .001), (w * .90, r - .010), (w, r - .045), (w * .985, R + .022), (w * .90, R + .002)], n, "tyre", core=(0, 0, 0))
    q.lathe(at, [(f - .004, R + .006), (f + .003, R), (f - .001, R - .010), (f - .016, R - .016)], n, "rim", core=out); q.lathe(at, [(f - .016, R - .016), (-w * .8, R - .030)], 28, "dark", flip=True, core=(0, 0, 0))
    if rim in ("steel", "dish", "heavy", "aero"):
        prof = dict(steel=[(f - .016, R - .016), (f - .050, R - .030), (f - .052, R * .70), (f - .022, R * .52), (f - .018, R * .34), (f - .030, R * .30), (f - .030, .001)], dish=[(f - .016, R - .016), (f - .010, R * .86), (f - .004, R * .60), (f - .020, R * .52), (f - .006, R * .36), (f + .004, R * .20), (f + .006, .001)], aero=[(f - .016, R - .016), (f - .006, R * .90), (f - .003, R * .55), (f - .010, R * .30), (f - .008, .001)],
            heavy=[(f - .016, R - .016), (f - .10, R - .040), (f - .13, R * .72), (f - .13, R * .52), (f - .05, R * .44), (f - .045, R * .30), (f - .02, R * .26), (f - .02, .001)])[rim]; m = "silver" if rim == "heavy" else "chrome" if rim == "dish" else "rim"; q.lathe(at, prof, 32, m, core=out); N, h0, hr, dd = dict(steel=(8, .80, .026, f - .046), dish=(0, 0, 0, 0), heavy=(8, .62, .042, f - .124), aero=(5, .70, .0, f))[rim]
        for i in range(N if hr else 0): a = 2 * pi * i / N; q.lathe(lambda t, h, d: (d, R * h0 * cos(a) + h * cos(t), R * h0 * sin(a) + h * sin(t)), [(dd, hr), (dd + .003, .0005)], 8, "dark", core=out)
        if rim == "aero":
            for i in range(5):                                                   # a closed cover with narrow slots
                a = 2 * pi * i / 5; V = [(f + .001 - .004 * abs(t - .5), h * cos(a + e * wd), h * sin(a + e * wd)) for t in seq(0, 1, 4) for h, wd in [(mix(R * .42, R * .88, t), .10 + .10 * t)] for e in (-1, 1)]; q.add(V, [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(4)], "dark", core=out)
        if rim in ("steel", "heavy"):
            for i in range(5 if rim == "steel" else 8): a = 2 * pi * i / (5 if rim == "steel" else 8) + .2; h1 = R * .42 if rim == "steel" else R * .36; q.lathe(lambda t, h, d: (d, h1 * cos(a) + h * cos(t), h1 * sin(a) + h * sin(t)), [(prof[4][0] - .004, .013), (prof[4][0] + .016, .011), (prof[4][0] + .016, .0005)], 6, "dark", core=out)
        return q
    q.lathe(at, [(-.020, R - .02), (-.020, .02)], 20, "dark", core=out); q.lathe(at, [(.004, R * .80), (.010, R * .79), (.010, R * .42)], 28, "disc", core=out); count, arms = RIMS[rim]
    for i in range(count):
        for lean, half in arms:
            a0 = 2 * pi * i / count + pi / 2; V = []; n2 = 5
            for t in seq(0, 1, n2):
                h = mix(.040, R - .010, t); c = a0 + lean * (.45 + .75 * t) * (1 if rim != "turbine" else 1 + 1.2 * t); hw = half * (1.25 - .55 * sin(pi * min(1, t * 1.15)) + .25 * t * t); d = f - .012 - .022 * (1 - t) ** 2 - .010 * sin(pi * t)
                for e, dd in ((-1, -.030), (-1, -.004), (-.72, 0), (.72, 0), (1, -.004), (1, -.030)): V.append((d + dd, h * cos(c) - e * hw * sin(c), h * sin(c) + e * hw * cos(c)))
            mid = np.mean(V, 0); q.add(V, [(6 * j + m, 6 * j + m + 1, 6 * j + m + 7, 6 * j + m + 6) for j in range(n2) for m in range(5)], "rim", core=(mid[0] - .06, mid[1], mid[2]))
    q.lathe(at, [(.02, .062), (f - .040, .060), (f - .032, .052), (f - .030, .034)], 18, "rim", core=(-.3, 0, 0)); q.lathe(at, [(f - .030, .034), (f - .024, .030), (f - .023, .001)], 14, "gloss", core=out)
    for i in range(5): a = 2 * pi * i / 5 + .3; q.lathe(lambda t, h, d: (d, .045 * cos(a) + h * cos(t), .045 * sin(a) + h * sin(t)), [(f - .026, .006), (f - .026, .0005)], 5, "dark", core=out)
    return q
def joined(parts): n = np.cumsum([0] + [len(p[0]) for p in parts]); V = np.concatenate([p[0] for p in parts]); return np.stack([V[:, 1], -V[:, 0], V[:, 2]], 1), np.concatenate([p[1] + o for p, o in zip(parts, n)]), np.concatenate([[p[2]] * len(p[1]) for p in parts])
def draw(name): k = Skin(car_kinds.derive(**car_kinds.CARS[name])); k.shell(); k.cabin(); glazing(k); doors(k); bonnet(k); mirrors(k); dress(k); return k
def make(name, out):
    if name in car_kinds.CARS: k = draw(name)
    else: import car_hull; k = car_hull.draw(name)
    c = k.c; V, F, M = joined(k.parts); skin = BVHTree.FromPolygons(V.tolist(), F.tolist()); q = {}; full = len(F); rim = c.style["rim"]
    v, f, m = joined(wheel(c.r, c.tyre, rim).parts); v = v * [1, -1, 1]; f = f[:, ::-1]                     # the wheel of the left side: outer side at +y
    for d in range(4):
        P, T, N = lighter(V, F, M, (17000, 6500, 2300, 900)[d], (0, .03, .12, .30)[d], 0., 3., .002)
        for i, x in enumerate(P):
            at, _, _, far = skin.find_nearest(x.tolist())
            if far > (.004, .012, .03, .07)[d]: P[i] = at
        a, b, g = (v, f, m) if d == 0 else lighter(v, f, m, (0, 800, 260, 80)[d], (0, .02, .10, .20)[d]); q.update({f"P{d}": np.float32(P), f"F{d}": np.int32(T), f"M{d}": N, f"p{d}": np.float32(a), f"f{d}": np.int32(b), f"m{d}": g})
    y = getattr(c, "track", None) or curve(c.axles[1], c.width) - .012 - c.tyre; np.savez_compressed(f"{out}/{name}.npz", hubs=np.float32([(c.axles[1], y, c.r), (c.axles[0], y, c.r)]), seats=np.float32(c.seat), **q); p = q["P0"]; print("car", name, p.min(0).round(3).tolist(), p.max(0).round(3).tolist(), full, [len(q[f"F{d}"]) for d in range(4)], [len(q[f"f{d}"]) for d in range(4)], flush=True)
if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    for name in a[1:]: make(name, a[0])

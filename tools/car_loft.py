"""blender -b --factory-startup --python tools/car_loft.py -- tools/models [name ...]
Draws ordinary cars from numbers alone: a family saloon, a small hatchback and a soft roader, for tools/cars.py.
How the skin is drawn (curves along the car, wheel openings cut by the lowest line, ends that wrap round, a cabin on top) follows art/coachwork.py of Strada,
MIT, Copyright (c) 2026 Leonxlnx and Strada contributors, see THIRD_PARTY.md. The cars themselves, their lamps, grilles, doors and wheels are our own: no make, no badge, no lettering.
Drawn with x across, y forward, z up, in metres; written as cars.py wants it, x forward and y left."""
import os, sys
from math import cos, sin, pi, sqrt, hypot, exp
from types import SimpleNamespace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from car_suv import lighter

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

# ---------- the three cars ----------
# width: half the width; waist: where the side ends and the shoulder begins; hood: the height along the middle; rise, rails, rake, brow: the cabin, its height, half its width on top, how far its middle
# stands back, and half its width below. flank: how far the door lies inside the widest line, by the distance below the waist. ends: how far the face lies back, by height; plan: how round it is from above.
CARS = dict(
    commuter=dict(tail=-2.35, nose=2.35, axles=(-1.33, 1.45), r=.335, tyre=.108, floor=.165,
        width=[(-2.35, .84), (-2.15, .885), (-1.8, .908), (-1.33, .918), (-.6, .910), (.3, .908), (1.0, .914), (1.45, .918), (1.85, .900), (2.12, .862), (2.35, .80)],
        waist=[(-2.35, .905), (-1.8, .925), (-1.2, .905), (-.4, .875), (.5, .850), (1.1, .825), (1.6, .790), (2.0, .745), (2.35, .700)],
        hood=[(-2.35, 1.028), (-2.15, 1.045), (-1.8, 1.055), (-1.0, 1.0), (0, .97), (1.05, .972), (1.45, .930), (1.85, .872), (2.15, .812), (2.35, .765)],
        shoulder=[(-2.35, .10), (-1.8, .085), (-.5, .060), (.6, .060), (1.45, .075), (2.0, .068), (2.35, .045)], roll=[(-2.35, .15), (-1.3, .14), (0, .10), (1.0, .12), (1.6, .17), (2.35, .16)],
        flank=[(0, 0), (.045, .003), (.085, .017), (.13, .024), (.30, .022), (.42, .012), (.50, .014), (.60, .040), (.72, .075)], ridge=.012,
        rear=[(.16, .150), (.24, .085), (.30, .045), (.40, .018), (.52, .006), (.60, .000), (.640, .010), (.665, .035), (.72, .046), (.90, .040), (.965, .022), (1.0, .016), (1.045, .030)],
        front=[(.16, .110), (.21, .050), (.27, .024), (.36, .010), (.47, .002), (.56, .004), (.63, .022), (.70, .050), (.765, .105)], plan=((.10, .045, .05), (.15, .09, .045)), join=(.90, .69),
        rise=[(-2.0, 1.030), (-1.80, 1.095), (-1.45, 1.225), (-1.08, 1.345), (-.70, 1.420), (-.25, 1.450), (.12, 1.440), (.36, 1.395), (.62, 1.285), (.95, 1.115), (1.24, .900)],
        rails=[(-2.0, .60), (-1.2, .578), (-.3, .600), (.3, .612), (.7, .655), (1.24, .735)], rake=[(-2.0, .17), (-1.0, .06), (0, -.02), (.4, -.10), (1.24, -.27)], brow=[(-2.0, .76), (-1.0, .825), (0, .842), (.7, .835), (1.24, .795)],
        screens=((-1.86, -1.06, .90), (.30, 1.135, .955)), side=(-1.60, .99), pillars=((-.12, .060), (-1.02, .035)), doors=(.98, -.12, -.93), spoiler=None),
    supermini=dict(tail=-2.03, nose=2.03, axles=(-1.345, 1.205), r=.315, tyre=.098, floor=.165,
        width=[(-2.03, .80), (-1.88, .845), (-1.6, .872), (-1.33, .880), (-.6, .872), (.3, .870), (.8, .874), (1.2, .880), (1.55, .862), (1.82, .820), (2.03, .755)],
        waist=[(-2.03, .930), (-1.6, .955), (-1.0, .935), (-.2, .905), (.5, .885), (1.0, .865), (1.4, .835), (1.75, .795), (2.03, .755)],
        hood=[(-2.03, .995), (-1.5, 1.01), (-.6, 1.0), (.4, 1.0), (.90, 1.015), (1.2, .985), (1.55, .930), (1.85, .872), (2.03, .825)],
        shoulder=[(-2.03, .060), (-1.4, .070), (-.4, .060), (.6, .060), (1.2, .078), (1.7, .072), (2.03, .050)], roll=[(-2.03, .12), (-1.2, .13), (0, .10), (.8, .12), (1.4, .18), (2.03, .17)],
        flank=[(0, 0), (.05, .004), (.12, .012), (.24, .024), (.36, .022), (.47, .010), (.55, .013), (.64, .038), (.76, .07)], ridge=.010,
        rear=[(.16, .130), (.24, .070), (.31, .028), (.42, .004), (.53, .000), (.590, .010), (.625, .034), (.70, .044), (.85, .046), (.94, .052), (.995, .066)],
        front=[(.16, .100), (.21, .046), (.28, .020), (.38, .006), (.50, .000), (.60, .008), (.69, .030), (.76, .060), (.825, .110)], plan=((.09, .04, .05), (.17, .10, .05)), join=(.925, .745),
        rise=[(-1.965, .985), (-1.915, 1.070), (-1.82, 1.235), (-1.725, 1.375), (-1.62, 1.432), (-1.25, 1.468), (-.60, 1.490), (-.05, 1.482), (.20, 1.445), (.48, 1.325), (.80, 1.155), (1.08, .930)],
        rails=[(-1.965, .712), (-1.82, .632), (-1.7, .566), (-.6, .588), (.2, .595), (.6, .640), (1.08, .705)], rake=[(-1.965, .085), (-1.6, .06), (0, -.02), (.3, -.09), (1.08, -.25)], brow=[(-1.965, .735), (-1.5, .785), (0, .805), (.6, .800), (1.08, .765)],
        screens=((-1.905, -1.70, .90), (.15, .985, .955)), side=(-1.60, .86), pillars=((-.20, .060), (-1.12, .040)), doors=(.80, -.20, -.98), spoiler=(-1.72, .15)),
    softroader=dict(tail=-2.28, nose=2.28, axles=(-1.29, 1.40), r=.362, tyre=.116, floor=.215,
        width=[(-2.28, .87), (-2.1, .912), (-1.75, .934), (-1.3, .942), (-.6, .934), (.3, .932), (.95, .937), (1.4, .942), (1.8, .926), (2.08, .885), (2.28, .82)],
        waist=[(-2.28, 1.005), (-1.8, 1.030), (-1.0, 1.015), (-.2, .995), (.6, .980), (1.1, .965), (1.6, .940), (2.0, .905), (2.28, .870)],
        hood=[(-2.28, 1.075), (-1.6, 1.09), (-.6, 1.08), (.5, 1.085), (1.05, 1.105), (1.4, 1.085), (1.8, 1.040), (2.1, .985), (2.28, .940)],
        shoulder=[(-2.28, .065), (-1.4, .072), (-.4, .064), (.6, .064), (1.4, .085), (1.9, .074), (2.28, .050)], roll=[(-2.28, .12), (-1.2, .13), (0, .10), (1.0, .12), (1.5, .16), (2.28, .15)],
        flank=[(0, 0), (.04, .002), (.085, .016), (.14, .024), (.32, .024), (.46, .010), (.54, .012), (.66, .034), (.80, .06)], ridge=.016,
        rear=[(.21, .130), (.29, .062), (.36, .024), (.48, .003), (.62, .000), (.680, .010), (.715, .036), (.80, .046), (.95, .046), (1.02, .054), (1.075, .070)],
        front=[(.21, .100), (.26, .046), (.33, .018), (.44, .004), (.58, .000), (.70, .006), (.80, .020), (.875, .048), (.94, .100)], plan=((.085, .04, .05), (.13, .09, .05)), join=(1.0, .86),
        rise=[(-2.215, 1.065), (-2.165, 1.145), (-2.06, 1.320), (-1.94, 1.490), (-1.82, 1.560), (-1.35, 1.612), (-.60, 1.650), (-.05, 1.645), (.22, 1.605), (.52, 1.460), (.85, 1.275), (1.19, 1.015)],
        rails=[(-2.215, .778), (-2.06, .690), (-1.9, .604), (-.6, .625), (.2, .632), (.6, .680), (1.19, .760)], rake=[(-2.215, .08), (-1.8, .05), (0, -.02), (.3, -.09), (1.19, -.25)], brow=[(-2.215, .800), (-1.7, .850), (0, .866), (.6, .862), (1.19, .825)],
        screens=((-2.15, -1.905, .90), (.17, 1.09, .955)), side=(-1.86, .95), pillars=((-.17, .065), (-1.10, .045)), doors=(.95, -.17, -.90), spoiler=(-1.93, .16)))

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
    def arch(self, y, z): c = self.c; return hypot(y - c.axles[0 if y < .05 else 1], max(0, z - c.r)) - (c.r + .032)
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
        V = self.fair(np.float64(verts), np.int32(faces)); self.add(V, faces, "paint"); self.lower = V, faces
        for s in (-1, 1):                                                       # the edge of the openings, folded in, and the wells behind
            def fold(yz, t):
                y, z = yz; a = c.axles[0 if y < .05 else 1]; r = Vector((y - a, max(0, z - c.r))); r = r.normalized() if r.length > 1e-6 else r; k = smooth(.04, 0, self.arch(y, z)); x, y0, z0 = self.wrap(s * self.side(y, z), y, z); return x - s * t[0], y0 - t[1] * r[0] * k, z0 - t[1] * r[1] * k
            for prof, mat in (([(0, 0), (.006, .004), (.014, .004)], "paint"), ([(.014, .004), (.40, .002)], "well")):
                v = [fold(b, t) for t in prof for b in body]; m = len(body); self.add(v, [(j * m + i, j * m + i + 1, j * m + m + i + 1, j * m + m + i) for j in range(len(prof) - 1) for i in range(m - 1)], mat, core=(s * .5, 0, 3.), flip=False)
            v = [fold(b, (.40, .002)) for b in body] + [(s * (self.side(*b) - .40), clamp(b[0], c.tail + .25, c.nose - .25), c.floor - .01) for b in body]; m = len(body); self.add(v, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], "well")
        x, a, b, z = .62, c.tail + .22, c.nose - .24, c.floor - .015; self.add([(-x, a, z + .06), (x, a, z + .06), (x, a + .5, z), (-x, a + .5, z), (x, b - .4, z), (-x, b - .4, z), (x, b, z + .04), (-x, b, z + .04)], [(0, 1, 2, 3), (3, 2, 4, 5), (5, 4, 6, 7)], "dark")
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
        V = [self.roof(s, u) if abs(u) <= 1 else self.pillar(s, abs(u) - 1, 1 if u > 0 else -1) for s in S for u in U]; V = [(x * .92, y + .05, z - .08) for x, y, z in V[:n]] + V + [(x * .985, y, z - .06) for x, y, z in V[-n:]]; F = [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(len(S) + 1) for i in range(n - 1)]; self.add(V, F, "paint")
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
            g, m, _, _ = self.tree.find_nearest(Vector(q), .1); t = Vector(p[min(i + 1, n)] - p[max(i - 1, 0)]).normalized(); o = Vector((0, clamp(g.y, self.c.tail + .7, self.c.nose - .7), .6)); m = m if m.dot(g - o) > 0 else -m; x = t.cross(m).normalized() * w / 2; V += [tuple(self.snap(g - x, .0028)), tuple(self.snap(g + x, .0028))]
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
        pane(.0035, 1., "gloss"); pane(.0065, .955, "glass")
        if i:                                                                   # wipers, lying at the foot of the glass
            for x0, x1 in ((-.80, -.02), (-.10, .70)):
                p = [k.snap(k.roof(hi - .055 - .05 * sin(pi * t), mix(x0, x1, t)), .016) for t in seq(0, 1, 8)]; k.add([(x, y + e, z + h) for x, y, z in p for e, h in ((-.008, 0), (0, .010), (.008, 0))], [(3 * j + a, 3 * j + a + 1, 3 * j + a + 4, 3 * j + a + 3) for j in range(8) for a in (0, 1)], "dark")
    a, b = c.side; S = k.along(a, b, 34)
    for s in (-1, 1):
        def at(y, t, d):
            u = (y - a) / (b - a); t0 = .13 + .22 * (1 - u) ** 7 + .10 * u ** 9; t1 = .895 - .16 * (1 - u) ** 7 - .03 * u ** 9; return k.pillar(mix(a, b, u), mix(t0, t1, t), s, d)
        def pane(y0, y1, t0, t1, d, mat, nv=5): Y = [y0] + [y for y in S if y0 + .008 < y < y1 - .008] + [y1]; T = seq(t0, t1, nv); n = len(T); k.add([at(y, t, d) for y in Y for t in T], [(i * n + j, i * n + j + 1, i * n + n + j + 1, i * n + n + j) for i in range(len(Y) - 1) for j in range(n - 1)], mat)
        pane(a, b, -.05, 1.05, .0055, "gloss"); cuts = [(p - w / 2, p + w / 2) for p, w in c.pillars[::-1]]; e = [a + .022] + [x for q in cuts for x in q] + [b - .030]
        for y0, y1 in zip(e[::2], e[1::2]): pane(y0, y1, .035, .965, .0085, "glass")
        pane(a + .01, b - .012, .985, 1.055, .0105, "chrome", 1)                # the bright strip below the windows
def doors(k):
    c = k.c; f, m, r = c.doors; low = c.floor + .125; R = c.r + .032; ax = c.axles[0]
    for s in (-1, 1):
        side = k.flat(s)
        def up(y):
            """From the waist over the shoulder to the glass."""
            q = [(x * s, y, z) for x, z in (k.top(y, a) for a in seq(1, .70, 8)) if x > curve(y, c.brow) + .004]; return q + [k.pillar(y, t, s) for t in (.99, .95, .91)]
        B = lambda y: curve(y, c.waist); K = lambda pts: [side(y, z, 0) for y, z in pts]
        k.seam(K([(f + .02, low), (f + .025, low + .20), (f + .01, B(f) - .10), (f - .01, B(f))]) + up(f - .01), .0065)
        k.seam(K([(m, low), (m, B(m))]) + up(m), .0065)
        turn = [(ax + (R + .055) * sin(t), c.r + (R + .055) * cos(t)) for t in seq(1.45, .72, 7)]; k.seam(K([(turn[0][0] + .01, low)] + turn + [(r - .02, B(r) - .06), (r - .05, B(r))]) + up(r - .05), .0065)
        k.seam(K([(y, low) for y in seq(turn[0][0] + .01, f + .02, 20)]), .0065)
        for y0 in (m + .13, r + .10):                                           # handles: a shaded hollow and a bar across it
            z = B(y0) - .055; k.sheet(side, y0 - .012, y0 + .165, z - .026, z + .020, .0022, "dark", 8, 2, .022, False)
            V = []; n = 9
            for i in range(n): t = i / (n - 1); h = .030 * sin(pi * t) ** .45 + .001; y = y0 + .155 * t; V += [side(y, z - .010, h * .55), side(y, z - .007, h), side(y, z + .008, h), side(y, z + .012, h * .55)]
            k.add(V, [(4 * i + j, 4 * i + j + 1, 4 * i + j + 5, 4 * i + j + 4) for i in range(n - 1) for j in range(3)], "paint")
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
    ring(prof, "paint", core); ring([(-.050, .93), (-.043, .87)], "dark", (x, y + .3, z)); ring([(-.043, .87), (-.043, .01)], "chrome", (x, y + .3, z))
    p = k.pillar(s0, 1.0, 1); a = np.float64(p) + (-.02, -.01, -.02); b = np.float64((x - .055, y + .01, z - .045)); V = []
    for m, e in ((a, .045), (b, .032)): V += [m + (0, e, .016), m + (0, e, -.016), m + (0, -e, -.016), m + (0, -e, .016)]
    q.add(V, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], "dark", core=(a + b) / 2)
def plate(k, e, z):
    w, h = .262, .058; s = k.round(e, 1); y = max(e * s(x, z + b, 0)[1] for x in (-w, 0, w) for b in (-h, h)) * e
    for g, d, m in ((1.06, .006, "dark"), (1., .010, "plate")): k.add([(a * w * g, y + e * d, z + b * h * g) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(0, 1, 2, 3)], m)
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
        end = c.tail if e < 0 else c.nose; lo = max(k.base(end), c.floor) + .004; a = curve(end, c.width) + abs(end - ax) - R - .16; k.sheet(k.round(e, 1), -a, a, lo, h, .010, "dark", 44, 3, .02)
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
    k.add(V, [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(len(prof) - 1) for i in range(n - 1)], "paint", core=(0, s0, z0 - .06)); m = len(prof); [k.add([V[j * n + i] for j in range(m)] + [tuple(np.mean([V[j * n + i] for j in range(m)], 0))], [(j, (j + 1) % m, m) for j in range(m)], "paint", core=(0, s0, z0)) for i in (0, n - 1)]
    k.add([(x, y - .004, z) for x, y, z in (V[5 * n + i] for i in range(5, n - 5))] + [(x, y - .008, z + .012) for x, y, z in (V[5 * n + i] for i in range(5, n - 5))], [(i, i + 1, n - 10 + i + 1, n - 10 + i) for i in range(n - 11)], "tail")
def rails(k):
    for s in (-1, 1):
        p = [np.float64(k.roof(y, .93 * s)) + (0, 0, .034 * min(1, 9 * min(t, 1 - t)) + .002) for t, y in ((t, mix(-1.62, .05, t)) for t in seq(0, 1, 18))]; V = [q + d for q in p for d in ((-.014, 0, -.012), (-.011, 0, .010), (.011, 0, .010), (.014, 0, -.012))]; k.add(V, [(4 * i + j, 4 * i + (j + 1) % 4, 4 * i + 4 + (j + 1) % 4, 4 * i + 4 + j) for i in range(18) for j in range(4)], "silver", core=(p[9][0], 0, 1.2))
def commuter(k):
    grille(k, .40, (.585, .600), (.672, .655), 2, "chrome"); grille(k, .56, (.262, .285), (.440, .400), 4)
    lamp(k, 1, 0, [("gloss", .425, 1.06, [(.425, .592), (.80, .586), (1.06, .660)], [(.425, .668), (.80, .706), (1.06, .716)], .006, .012), ("lens", .437, 1.045, [(.437, .601), (.80, .596), (1.045, .667)], [(.437, .660), (.80, .697), (1.045, .708)], .009, .01),
        ("white", .445, .99, [(.445, .600), (.80, .596), (.99, .642)], [(.445, .608), (.80, .605), (.99, .652)], .0115, 0), ("head", .55, .67, .608, .680, .0125, .034), ("turn", .83, 1.0, [(.83, .640), (1.0, .672)], [(.83, .660), (1.0, .688)], .0125, .006)])
    lamp(k, 1, 0, [("gloss", .69, .775, .270, .455, .006, .02), ("dark", .70, .765, .282, .443, .009, .016)])
    lamp(k, -1, 0, [("gloss", .40, 1.12, [(.40, .775), (1.12, .800)], [(.40, .862), (.85, .885), (1.12, .882)], .006, .015), ("tail", .41, 1.11, [(.41, .784), (1.11, .808)], [(.41, .854), (.85, .877), (1.11, .874)], .009, .012), ("turn", .62, .84, [(.62, .795), (.84, .802)], [(.62, .816), (.84, .823)], .0115, .006), ("back", .45, .58, .794, .814, .0115, .006)])
    k.sheet(k.round(-1, 1), -.40, .40, .812, .832, .008, "chrome", 20, 1); at = k.round(-1, 1); k.sheet(at, -.60, .60, .245, .345, .008, "dark", 22, 3, .03)
    lamp(k, -1, 0, [("reflector", .66, .84, .405, .430, .007, .006), ("chrome", .40, .56, .262, .318, .011, .018), ("dark", .41, .55, .271, .309, .0125, .014)]); plate(k, 1, .505); plate(k, -1, .72)
    lid(k, .64, .905); valance(k, .238, .232); sill(k, .055, "dark")
def lid(k, low, high):
    """The gaps of the boot lid, and the one above the bumper."""
    at = k.round(-1, 1)
    for s in (-1, 1): r = k.round(-1, s); k.seam([r(.60 + .02 * (z - low), z, 0) for z in seq(low, high, 8)], .0065); k.seam([r(p, low - .004, 0) for p in seq(.60, 1.18, 12)], .0065)
    k.seam([at(p, low, 0) for p in seq(-.60, .60, 24)], .0065)
    if k.c.spoiler is None:
        c = k.c; a, b = c.tail + .03, c.rise[0][0] + .12; w = lambda y: (curve(y, c.width) - curve(y, c.roll)) * .97
        for s in (-1, 1): k.seam([k.wrap(s * w(y), y, k.height(y, w(y))) for y in seq(a, b, 8)], .006)
def supermini(k):
    grille(k, .36, (.640, .650), (.700, .690), 1, "chrome"); grille(k, .50, (.265, .290), (.470, .430), 5)
    lamp(k, 1, 0, [("gloss", .40, .95, [(.40, .640), (.66, .612), (.95, .700)], [(.40, .716), (.72, .764), (.95, .776)], .006, .03), ("lens", .412, .936, [(.412, .650), (.66, .623), (.936, .706)], [(.412, .706), (.72, .754), (.936, .767)], .009, .027),
        ("head", .50, .625, .645, .728, .0125, .036), ("white", .44, .87, [(.44, .650), (.66, .626), (.87, .684)], [(.44, .658), (.66, .635), (.87, .694)], .0125, 0), ("turn", .70, .86, [(.70, .690), (.86, .716)], [(.70, .722), (.86, .742)], .0125, .012)])
    lamp(k, 1, 0, [("gloss", .60, .76, .315, .425, .006, .045), ("dark", .608, .752, .323, .417, .009, .04), ("lens", .645, .715, .336, .404, .012, .032)])
    lamp(k, -1, 0, [("gloss", .56, 1.00, [(.56, .720), (.80, .690), (1.0, .740)], [(.56, .880), (.80, .912), (1.0, .905)], .006, .03), ("tail", .57, .988, [(.57, .730), (.80, .700), (.988, .748)], [(.57, .871), (.80, .902), (.988, .896)], .009, .026), ("turn", .62, .80, .812, .842, .0115, .012), ("back", .62, .78, .745, .775, .0115, .012)])
    at = k.round(-1, 1); k.sheet(at, -.56, .56, .235, .345, .008, "dark", 20, 3, .03); lamp(k, -1, 0, [("reflector", .62, .78, .400, .425, .007, .006)]); plate(k, 1, .545); plate(k, -1, .735); lid(k, .60, .92); spoiler(k); valance(k, .232, .236); sill(k, .050, "dark")
def softroader(k):
    grille(k, .42, (.640, .660), (.830, .800), 3, "chrome", r=.045); grille(k, .55, (.335, .350), (.470, .445), 3)
    lamp(k, 1, 0, [("gloss", .47, 1.04, [(.47, .775), (.80, .772), (1.04, .820)], [(.47, .825), (.80, .850), (1.04, .866)], .006, .012), ("white", .48, .80, .800, .816, .0095, .006), ("turn", .83, 1.02, [(.83, .802), (1.02, .832)], [(.83, .822), (1.02, .850)], .0095, .006),
        ("gloss", .56, .90, [(.56, .585), (.90, .600)], [(.56, .715), (.90, .725)], .006, .035), ("lens", .572, .888, [(.572, .597), (.888, .611)], [(.572, .704), (.888, .714)], .009, .030), ("head", .665, .80, .611, .701, .0125, .042)])
    lamp(k, -1, 0, [("gloss", .42, 1.12, [(.42, .885), (.80, .845), (1.12, .885)], [(.42, .955), (.80, .978), (1.12, .975)], .006, .02), ("tail", .43, 1.108, [(.43, .893), (.80, .854), (1.108, .893)], [(.43, .947), (.80, .969), (1.108, .966)], .009, .017), ("turn", .62, .84, .900, .922, .0115, .008), ("back", .62, .80, .868, .886, .0115, .008)])
    at = k.round(-1, 1); k.sheet(at, -.42, .42, .912, .928, .008, "gloss", 20, 1)
    valance(k, .395, .318); [k.sheet(k.round(e, 1), -.42, .42, .262, .300, .019, "silver", 20, 1, .015) for e in (1, -1)]
    lamp(k, -1, 0, [("reflector", .66, .86, .425, .450, .007, .006)]); plate(k, 1, .545); plate(k, -1, .79); lid(k, .69, .99); spoiler(k); rails(k); cladding(k); sill(k, .105, "dark", .014)

def wheel(k, name):
    """One wheel round its own middle, its outer side at +x: tyre, rim with its spokes, brake disc."""
    r, w = k.c.r, k.c.tyre; R = r - (.098 if name != "softroader" else .110); q = Skin(dict(tail=-2., nose=2.)); at = lambda a, h, d: (d, h * cos(a), h * sin(a)); n = 52; out = (-9., 0, 0)
    q.lathe(at, [(-w * .80, R), (-w * .98, R + .025), (-w, r - .045), (-w * .93, r - .013), (-w * .80, r - .002), (-w * .3, r), (w * .3, r), (w * .80, r - .002), (w * .93, r - .013), (w, r - .045), (w * .985, R + .022), (w * .90, R + .002)], n, "tyre", core=(0, 0, 0))
    f = w - .008; q.lathe(at, [(f - .004, R + .006), (f + .003, R), (f - .001, R - .010), (f - .016, R - .016)], n, "rim", core=out); q.lathe(at, [(f - .016, R - .016), (-w * .8, R - .030)], 36, "dark", flip=True, core=(0, 0, 0)); q.lathe(at, [(-.020, R - .02), (-.020, .02)], 24, "dark", core=out); q.lathe(at, [(.004, R * .80), (.010, R * .79), (.010, R * .42)], 36, "disc", core=out)
    count, arms = dict(commuter=(5, ((-.17, .013), (.17, .013))), supermini=(8, ((0, .020),)), softroader=(5, ((0, .044),)))[name]
    for i in range(count):
        for lean, half in arms:
            a0 = 2 * pi * i / count + pi / 2; V = []; n2 = 8
            for t in seq(0, 1, n2):
                h = mix(.040, R - .010, t); c = a0 + lean * (.45 + .75 * t); hw = half * (1.25 - .55 * sin(pi * min(1, t * 1.15)) + .25 * t * t); d = f - .012 - .022 * (1 - t) ** 2 - .010 * sin(pi * t)
                for e, dd in ((-1, -.030), (-1, -.004), (-.72, 0), (.72, 0), (1, -.004), (1, -.030)): V.append((d + dd, h * cos(c) - e * hw * sin(c), h * sin(c) + e * hw * cos(c)))
            mid = np.mean(V, 0); q.add(V, [(6 * j + m, 6 * j + m + 1, 6 * j + m + 7, 6 * j + m + 6) for j in range(n2) for m in range(5)], "rim", core=(mid[0] - .06, mid[1], mid[2]))
    q.lathe(at, [(.02, .062), (f - .040, .060), (f - .032, .052), (f - .030, .034)], 24, "rim", core=(-.3, 0, 0)); q.lathe(at, [(f - .030, .034), (f - .024, .030), (f - .023, .001)], 20, "gloss", core=out)
    for i in range(5): a = 2 * pi * i / 5 + .3; q.lathe(lambda t, h, d: (d, .045 * cos(a) + h * cos(t), .045 * sin(a) + h * sin(t)), [(f - .034, .007), (f - .026, .006), (f - .026, .0005)], 6, "dark", core=out)
    return q
def joined(parts): n = np.cumsum([0] + [len(p[0]) for p in parts]); V = np.concatenate([p[0] for p in parts]); return np.stack([V[:, 1], -V[:, 0], V[:, 2]], 1), np.concatenate([p[1] + o for p, o in zip(parts, n)]), np.concatenate([[p[2]] * len(p[1]) for p in parts])
def make(name, out):
    k = Skin(CARS[name]); c = k.c; k.shell(); k.cabin(); glazing(k); doors(k); bonnet(k); mirrors(k); globals()[name](k); V, F, M = joined(k.parts); skin = BVHTree.FromPolygons(V.tolist(), F.tolist()); q = {}
    v, f, m = joined(wheel(k, name).parts); v = v * [1, -1, 1]; v = v[:, [0, 1, 2]]; f = f[:, ::-1]                     # the wheel of the left side: outer side at +y
    for d in range(4):
        P, T, N = (V, F, M) if d == 0 else lighter(V, F, M, (0, 10500, 3200, 1100)[d], (0, .03, .12, .30)[d], 0., 3., .002)
        for i, x in enumerate(P if d else ()):
            at, _, _, far = skin.find_nearest(x.tolist())
            if far > (0, .012, .03, .07)[d]: P[i] = at
        a, b, g = (v, f, m) if d == 0 else lighter(v, f, m, (0, 1300, 380, 96)[d], (0, .02, .10, .20)[d]); q.update({f"P{d}": np.float32(P), f"F{d}": np.int32(T), f"M{d}": N, f"p{d}": np.float32(a), f"f{d}": np.int32(b), f"m{d}": g})
    y = curve(c.axles[1], c.width) - .012 - c.tyre; np.savez_compressed(f"{out}/{name}.npz", hubs=np.float32([(c.axles[1], y, c.r), (c.axles[0], y, c.r)]), **q); p = q["P0"]; print("car", name, p.min(0).round(3).tolist(), p.max(0).round(3).tolist(), [len(q[f"F{d}"]) for d in range(4)], [len(q[f"f{d}"]) for d in range(4)], {str(x): int((M == x).sum()) for x in np.unique(M)}, flush=True)
if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    for name in a[1:] or CARS: make(name, a[0])

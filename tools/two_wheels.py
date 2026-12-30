"""Builds src/two_wheels.bin: a city bicycle, a motorbike and a scooter without their riders, and helmets, in the same layout as cars.bin. Usage: py tools/two_wheels.py
The riders, and the cranks of the bicycle, are put on them by src/figures.rs. Places in metres: x forward, y left, z up, origin between the wheels on the road.
The motorbike and the full helmet follow the proportions and the way of building of scripts/blender/motorbike.py of TOKYO OPEN DRIVE (https://github.com/kexi/tokyo-od-game, MIT licence, see THIRD_PARTY.md). They copy no maker's shape and carry no name."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cars

class Mesh:
    def __init__(o): o.parts = []                                    # (material, P, F, wheel)
    def grid(o, mat, P, flip=False, wheel=None, mirror=True):
        """P: (n, m, 3), or a function that gives the material of each cell (i, j)."""
        n, m = P.shape[:2]; i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"); a = i * m + j; q = np.stack([a, a + m, a + m + 1, a + 1], -1).reshape(-1, 4); names = np.array([mat(x, y) for x, y in zip(i.ravel(), j.ravel())]) if callable(mat) else np.full(len(q), mat)
        for k in dict.fromkeys(names):
            if k: f = q[names == k]; F = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]); o.add(k, P.reshape(-1, 3), F[:, ::-1] if flip else F, wheel, mirror)
    def add(o, mat, P, F, wheel=None, mirror=False):
        P = np.float64(P); F = np.asarray(F); T = P[F]; good = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 1e-9; F = F[good]
        if len(F): o.parts.append((mat, P, F, wheel))
        if len(F) and mirror: o.parts.append(({"left": "right"}.get(mat, mat), P * [1, -1, 1], F[:, ::-1], None if wheel is None else wheel))
    def box(o, mat, c, d, r=.0, mirror=False, wheel=None, n=1):
        """A box, its edges cut by r."""
        c, d = np.float64(c), np.float64(d) / 2; r = min(r, d.min() * .95)
        if r <= 0: V = np.float64([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * d + c; F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]; o.add(mat, V, F, wheel, mirror); return
        u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 4 * (n + 1) + 1), np.linspace(-np.pi / 2, np.pi / 2, 2 * (n + 1) + 1), indexing="ij"); q = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], -1); P = c + np.where(np.abs(q) < 1e-9, 0, np.sign(q)) * (d - r) + q * r
        o.grid(mat, P, mirror=mirror, wheel=wheel)
    def lathe(o, mat, c, prof, n, wheel, side, phase=0.):
        """Turns (radius, y) points around an axle along y."""
        a = np.linspace(0, 2 * np.pi, n + 1) + phase; r, y = np.float64(prof).T; P = np.stack([c[0] + np.cos(a)[:, None] * r, np.broadcast_to(c[1] + side * y, (n + 1, len(r))), c[2] + np.sin(a)[:, None] * r], -1); o.grid(mat, P, flip=side > 0, wheel=wheel, mirror=False)
R, FRONT, REAR, CRANK, SEAT, GRIP = .34, (.56, .34), (-.50, .34), (-.06, .29), (-.23, .93), (.30, .27, 1.04)   # figures.rs knows CRANK, SEAT and GRIP too
def tube(M, mat, points, r, n, mirror=False):
    """A round tube along points; r: one radius, or one for each point."""
    P = np.float64(points); r = np.broadcast_to(r, len(P)); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); rows = []; U = np.cross(T[0], [0, 1, 0] if abs(T[0][1]) < .9 else [1, 0, 0]); a = np.linspace(0, 2 * np.pi, n + 1)
    for p, t, q in zip(P, T, r): U = U - t * (U @ t); U /= np.linalg.norm(U); W = np.cross(t, U); rows.append(p + q * (np.cos(a)[:, None] * U + np.sin(a)[:, None] * W))
    rows = [np.repeat(P[:1], n + 1, 0)] + rows + [np.repeat(P[-1:], n + 1, 0)]; M.grid(mat, np.stack(rows), mirror=mirror, flip=True)
def wheel(M, c, steer, d):
    w = ((c[0], 0., c[1]), 2 if steer else 1, R); n = (40, 24, 14, 8)[d]; r = R - .001; mid = (c[0], 0., c[1])
    ring = lambda rad, wide, m: [(rad + wide * np.cos(a), wide * np.sin(a)) for a in np.linspace(-np.pi, np.pi, m + 1)]
    M.lathe("tyre", mid, ring(r - .019, .019, (10, 6, 4, 3)[d]), n, w, -1)
    if d < 3: M.lathe("chrome", mid, ring(r - .046, .011, (8, 4, 3)[d]), n, w, -1); M.lathe("dark", mid, [(0, -.045), (.022, -.045), (.022, .045), (0, .045)], (10, 8, 5)[d], w, -1)
    for a in np.arange((28, 14, 7, 0)[d]) * 2 * np.pi / max((28, 14, 7, 1)[d], 1):                   # spokes, crossing from the two ends of the hub
        i = round(a * 28 / (2 * np.pi)); side = (-1) ** i * .03; b = a + (.35 if i % 4 < 2 else -.35); s = (.0013, .002, .004)[d]; p = np.float64([c[0] + .02 * np.cos(b), side, c[1] + .02 * np.sin(b)]); q = np.float64([c[0] + (r - .05) * np.cos(a), 0, c[1] + (r - .05) * np.sin(a)]); t = (q - p) / np.linalg.norm(q - p); u = np.cross(t, [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(t, u)
        k = [e + s * (x * u + y * v) for e in (p, q) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]; M.add("chrome", k, [f for j in range(4) for f in ((j, 4 + j, 4 + (j + 1) % 4), (j, 4 + (j + 1) % 4, (j + 1) % 4))], w)
def bicycle(name, d):
    M = Mesh(); n = (12, 8, 5, 3)[d]; T = lambda mat, p, r, **k: tube(M, mat, p, r, n, **k); wheel(M, FRONT, True, d); wheel(M, REAR, False, d)
    head, low, crank, seat = (.36, 0, .80), (.395, 0, .69), (CRANK[0], 0, CRANK[1]), (SEAT[0] + .02, 0, SEAT[1] - .10); lug = (-.175, 0, .66)
    T("paint", [low, crank], .017); T("paint", [head, lug], .015); T("paint", [crank, (-.19, 0, .72)], .016); T("paint", [(.35, 0, .84), (.402, 0, .67)], .020)
    T("chrome", [(-.18, 0, .68), seat], .0125); T("paint", [(CRANK[0], .035, CRANK[1]), (REAR[0], .062, REAR[1])], .009, mirror=True); T("paint", [(-.18, .015, .69), (REAR[0], .062, REAR[1])], .007, mirror=True)
    T("paint", [(.402, .02, .68), (.43, .055, .60), (.47, .058, .50), FRONT[:1] + (.055,) + FRONT[1:]], (.014, .013, .012, .009), mirror=True); T("chrome", [(.35, 0, .83), (.325, 0, .96), (.36, 0, 1.0)], .012)
    bar = [(.36, 0, 1.0), (.375, .10, 1.01), (.37, .20, 1.035), (GRIP[0] + .03, GRIP[1] - .03, GRIP[2])]; T("chrome", bar, .011, mirror=True); T("dark", [bar[-1], (GRIP[0] - .07, GRIP[1] + .035, GRIP[2] - .005)], .016, mirror=True)
    # Saddle: wide behind, narrow in front.
    a = np.linspace(-np.pi, np.pi, (17, 11, 9, 7)[d]); x = np.linspace(0, 1, (8, 5, 3, 3)[d]); w = np.interp(x, [0, .12, .35, .7, .95, 1], [.02, .075, .075, .028, .018, .004]); M.grid("dark", np.stack([np.stack([np.full_like(a, SEAT[0] - .12 + .27 * u), v * np.cos(a), SEAT[1] - .025 + (.030 if 0 < u < 1 else .008) * np.sin(a) * np.where(np.sin(a) > 0, 1, 1.4)], -1) for u, v in zip(x, w)]), mirror=False)
    if d < 3:
        for c, (s, e) in ((FRONT, (.15, 2.3)), (REAR, (.35, 3.5))):          # mudguards
            b = np.linspace(s, e, (16, 10, 6)[d]); k = np.linspace(-1, 1, (6, 4, 3)[d]); r = R + .018; P = np.stack([np.stack([c[0] + (r - .012 * k ** 2) * np.cos(q), .026 * k, c[1] + (r - .012 * k ** 2) * np.sin(q)], -1) for q in b]); M.grid("gloss", P, mirror=False); M.grid("gloss", P - [0, 0, .001], mirror=False, flip=True)
        M.box("dark", (-.28, -.055, .315), (.50, .014, .075), .03)            # chain guard
        M.box("reflector", (-.603, 0, .715), (.012, .06, .045)); M.box("silver", (.405, 0, .85), (.07, .055, .055), .02); M.box("lens", (.442, 0, .85), (.008, .045, .045))
        T("chrome", [(-.60, .055, .735), (-.24, .055, .735)], .005, mirror=True); T("chrome", [(-.55, .055, .735), (REAR[0], .066, REAR[1])], .004, mirror=True)
        for q in np.linspace(-.58, -.28, (5, 4, 2)[d]): M.box("chrome", (q, 0, .737), (.012, .12, .006))
    return M

# ---- motorbike and scooter
def curve(p, n):
    """A smooth line through points, n steps for each stretch."""
    p = np.float64(p); q = np.r_[2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]]; t = (np.arange(n) / n)[:, None]; return np.r_[tuple(.5 * (2 * q[i] + (q[i + 1] - q[i - 1]) * t + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t ** 2 + (3 * q[i] - q[i - 1] - 3 * q[i + 1] + q[i + 2]) * t ** 3) for i in range(1, len(p))) + (p[-1:],)]
def shell(M, mat, rows, d, n=2.4, segs=(28, 16, 8, 5), steps=(3, 2, 1, 1), y=0., shape=None, mirror=False):
    """A rounded body along x through (x, half the width, bottom, top), its section between an ellipse (n = 2) and a box."""
    Q = curve(sorted(rows), steps[d]); caps = ((25, 50, 72, 90), (40, 90), (90,), (90,))[d]; ends = []
    for e, way in ((Q[0], -1), (Q[-1], 1)):
        r = .35 * min(e[1], (e[3] - e[2]) / 2); ends.append([(e[0] + way * r * np.sin(a), max(e[1] * np.cos(a), 1e-4), (e[2] + e[3]) / 2 - (e[3] - e[2]) / 2 * np.cos(a), (e[2] + e[3]) / 2 + (e[3] - e[2]) / 2 * np.cos(a) + 1e-5) for a in np.radians(caps)])
    Q = np.r_[ends[0][::-1], Q, ends[1]]; a = np.linspace(0, 2 * np.pi, segs[d] + 1); f = lambda v: np.sign(v) * np.abs(v) ** (2 / n); c, s = f(np.cos(a)), f(np.sin(a))
    P = np.stack([np.stack([np.full_like(a, x), y + w * c, (lo + hi) / 2 + (hi - lo) / 2 * s], -1) for x, w, lo, hi in Q]); P = shape(P) if shape else P; M.grid(mat, P, mirror=mirror, flip=True)
def guard(M, mat, c, r, half, a0, a1, d):
    """A mudguard from the angle a0 to a1; 0 ahead, 90 up."""
    k = np.linspace(-1, 1, (9, 5, 3)[d]); P = np.stack([np.stack([c[0] + (r - .03 * k ** 4 - .006 * k ** 2) * np.cos(q), half * k * min(1, .72 + 3 * min(q - np.radians(a0), np.radians(a1) - q)), c[1] + (r - .03 * k ** 4 - .006 * k ** 2) * np.sin(q)], -1) for q in np.radians(np.linspace(a0, a1, (18, 9, 5)[d]))]); M.grid(mat, P, mirror=False, flip=True); M.grid("dark", P - [0, 0, .002], mirror=False)
def cast(M, c, r, wide, rim, steer, d, disc, spokes=5):
    """A cast wheel: tyre with a round tread, rim, spokes in pairs, brake disc on the right."""
    w = ((c[0], 0., c[1]), 2 if steer else 1, r); n = (44, 26, 14, 8)[d]; r -= .001; h = wide / 2; mid = (c[0], 0., c[1]); L = lambda m, prof, k=n: M.lathe(m, mid, prof, k, w, 1)
    a = np.radians(np.linspace(-64, 64, (9, 7, 5, 3)[d])); tread = [(r - .62 * h * (1 - np.cos(q)), h * np.sin(q) / np.sin(np.radians(64))) for q in a]; L("tyre", [(rim, -.8 * h), ((rim + tread[0][0]) / 2, -.97 * h), *tread, ((rim + tread[0][0]) / 2, .97 * h), (rim, .8 * h)])
    if d == 3: L("dark", [(0, -.4 * h), (rim, -.8 * h)]); L("dark", [(rim, .8 * h), (0, .4 * h)]); return
    L("gloss", [(rim, .8 * h), (rim - .012, .76 * h), (rim - .030, .15 * h), (rim - .030, -.15 * h), (rim - .012, -.76 * h), (rim, -.8 * h)]); L("gloss", [(rim + .003, .8 * h), (rim, .8 * h)]); L("silver", [(0, -.056), (.030, -.056), (.034, -.036), (.048, -.030), (.048, .030), (.034, .036), (.030, .056), (0, .056)], (18, 10, 6)[d])
    m = (8, 6, 4)[d]; q = np.linspace(0, 2 * np.pi, m + 1)
    for i in range(spokes):
        for lean in ((-1, 1) if d < 2 else (0,)):
            a = 2 * np.pi * i / spokes + lean * .10; b = a + lean * .13; at = lambda a, k: np.float64([c[0] + k * np.cos(a), 0, c[1] + k * np.sin(a)]); s, e = at(a, .040), at(b, rim - .024); t = (e - s) / np.linalg.norm(e - s); u = np.cross([0, 1, 0], t); wide_ = 1. if d < 2 else 2.
            M.grid("gloss", np.stack([s + (e - s) * k + np.sin(q)[:, None] * u * x * wide_ + np.cos(q)[:, None] * np.float64([0, y, 0]) for k, x, y in ((0, .017, .030), (.5, .0095, .019), (1, .015, .017))]), wheel=w, mirror=False)
    for y in (-.060,) if disc else (): L("disc", [(disc * .62, y - .003), (disc, y - .003), (disc, y + .003), (disc * .62, y + .003), (disc * .62, y - .003)]); L("dark", [(.03, y), (disc * .64, y)]); L("dark", [(disc * .64, y + .001), (.03, y + .001)])
def disc(M, mat, c, r, out, d):
    """A round glass that bulges forward by `out`."""
    q = np.linspace(0, 2 * np.pi, (29, 17, 9, 7)[d]); M.grid(mat, np.stack([np.stack([np.full_like(q, c[0] + x * out), c[1] + r * k * np.cos(q), c[2] + r * k * np.sin(q)], -1) for x, k in ((-1.5, 1), (0, 1), (.6, .75), (.9, .4), (1, .001))]), mirror=False, flip=True)
def lamps(M, tail, head, turn, d, r=.080):
    """Rear lamp and number plate, headlamp, and indicators at (x, y, z)."""
    M.box("tail", tail, (.022, .10, .034), .008, n=2 if d == 0 else 1); disc(M, "head", head, r, .016, d); d < 2 and disc(M, "chrome", (head[0] - .012, *head[1:]), r + .008, .008, d)
    if d < 2:
        for x, y, z in turn: M.box("left", (x, y, z), (.045, .055, .032), .012, mirror=True); tube(M, "dark", [(x, y - .02, z), (x, .03, z + .005)], .006, 5, True)
def mirrors(M, foot, at, d):
    if d < 3: tube(M, "dark", curve([foot, ((foot[0] + at[0]) / 2 + .01, (foot[1] + at[1]) / 2 - .01, (foot[2] + at[2]) / 2), at], (4, 2, 1)[d]), .0055, (6, 5, 3)[d], True)
    M.box("dark", at, (.026, .115, .068), .013, True, n=2 if d == 0 else 1); d < 2 and M.box("chrome", (at[0] - .0135, at[1], at[2]), (.002, .098, .052), mirror=True)
def fork(M, axle, rake, half, top, d, r=.030):
    up = np.float64([-np.sin(rake), 0, np.cos(rake)]); n = (12, 8, 5, 3)[d]; f = np.float64([axle[0], half, axle[1]]); g = (top - axle[1]) / up[2]
    tube(M, "silver", [f + up * k for k in (-.03, -.01, .05, .27, .29, .305)], [r * k for k in (.55, .95, 1, 1, 1.12, 1.12)], n, True); tube(M, "chrome", [f + up * .30, f + up * g], r * .7, n, True)
    if d < 3: tube(M, "steel", [f * [1, -1, 1], f], .010, 6); [tube(M, "dark", [f * [1, -1, 1] + up * k - [0, 0, 0], f + up * k], .024, 8) for k in (g - .02, g - .17)]
    return np.float64([axle[0], 0, axle[1]]) + up * g
def motorbike(d):
    M = Mesh(); F, B = (.69, .293), (-.69, .314); n = (12, 8, 5, 3)[d]; T = lambda mat, p, r, mirror=False, k=4: tube(M, mat, curve(p, (k, 2, 1, 1)[d]) if len(p) > 2 else p, r, n, mirror)
    cast(M, F, .293, .110, .218, True, d, .145); cast(M, B, .314, .140, .218, False, d, .11); top = fork(M, F, np.radians(25), .095, .925, d); axis = lambda z: .79 - z * np.tan(np.radians(25))
    # Frame, swing arm and foot rests.
    T("dark", [(axis(.72), 0, .72), (axis(.88), 0, .88)], .036)
    T("dark", [(axis(.855) - .02, .035, .855), (.24, .105, .785), (.06, .135, .70), (-.10, .135, .585), (-.205, .125, .455)], .015, True); T("silver", [(-.21, .105, .44), (-.64, .106, .325), (-.735, .106, .314)], (.030 if d > 1 else np.linspace(.032, .020, (9, 5)[d])), True)
    if d < 2:
        T("dark", [(axis(.715) - .02, .035, .715), (.27, .115, .625), (.10, .14, .56), (-.08, .14, .505)], .0135, True); T("dark", [(-.10, .128, .60), (-.28, .105, .715), (-.52, .085, .755), (-.80, .062, .785)], .0125, True); T("dark", [(-.50, .105, .765), (-.60, .15, .81), (-.80, .135, .838), (-.87, .05, .842)], .0095, True)
        M.box("silver", (-.185, .150, .375), (.075, .016, .14), .006, True); T("dark", [(-.16, .165, .335), (-.16, .25, .337)], .013, True); T("silver", [(-.38, .10, .62), (-.44, .14, .50), (-.47, .146, .425)], .010, True); T("dark", [(-.47, .15, .425), (-.47, .215, .432)], .011, True); T("steel", [(-.13, .165, .345), (-.05, .178, .325), (.015, .18, .345), (.015, .21, .347)], .0065, True)
        T("dark", [(-.38, 0, .40), (-.24, 0, .70)], .030); T("steel", [(-.40, .11, .30), (-.24, .15, .225), (-.10, .115, .255)][::-1], .0095)
    # Tank with room for the knees, seat, tail, side covers, shrouds beside the radiator.
    def knees(P): x, y, z = P[..., 0], P[..., 1], P[..., 2]; b = lambda v, m, s: np.exp(-((v - m) / s) ** 2); return np.stack([x, y - np.sign(y) * .034 * b(x, .02, .13) * b(z, .835, .055) * np.minimum(1, np.abs(y) / .09), z], -1)
    shell(M, "paint", [(-.08, .075, .775, .85), (-.03, .118, .762, .902), (.07, .158, .752, .970), (.20, .180, .748, 1.006), (.32, .172, .758, .998), (.40, .128, .785, .958), (.43, .09, .81, .925)], d, 2.5, shape=knees)
    shell(M, "dark", [(-.055, .08, .755, .81), (-.11, .118, .748, .80), (-.21, .142, .742, .79), (-.33, .145, .744, .794), (-.415, .122, .76, .826), (-.47, .112, .78, .866), (-.59, .10, .795, .876), (-.69, .074, .808, .872)], d, 3., steps=(2, 1, 1, 1)); shell(M, "paint", [(-.36, .122, .69, .768), (-.48, .118, .705, .80), (-.64, .098, .735, .826), (-.80, .072, .77, .842), (-.89, .048, .795, .842)], d, 2.8, steps=(2, 1, 1, 1))
    if d < 3: shell(M, "paint", [(-.33, .012, .64, .725), (-.22, .017, .56, .745), (-.085, .014, .59, .745)], d, 3., (14, 8, 5), y=.14, mirror=True); shell(M, "paint", [(.225, .022, .74, .84), (.30, .030, .63, .885), (.38, .030, .66, .90), (.435, .016, .77, .835)], d, 3., (14, 8, 5), y=.168, mirror=True); M.box("dark", (.365, 0, .665), (.03, .28, .24), .008)
    # Engine with fins and covers, exhaust on the right.
    M.box("steel", (.055, 0, .40), (.37, .225, .175), .03); M.box("steel", (.08, 0, .295), (.25, .17, .075), .02); M.box("steel", (-.06, 0, .47), (.16, .215, .12), .028); base, tilt = np.float64([.155, 0, .475]), np.float64([[np.cos(.34), 0, np.sin(.34)], [0, 1, 0], [-np.sin(.34), 0, np.cos(.34)]])
    def on(mat, c, size, r): N = Mesh(); N.box(mat, c, size, r); [M.add(m, base + P @ tilt.T, F_) for m, P, F_, _ in N.parts]
    on("steel", (0, 0, .055), (.135, .20, .135), .01); on("steel", (0, 0, .15), (.15, .215, .05), .01); on("dark", (0, 0, .192), (.14, .205, .042), .016); [on("steel", (0, 0, .022 + .021 * k), (.16, .228, .006), 0) for k in range(5 if d == 0 else 0)]
    if d < 3:
        for s, x, z, r in ((1, .03, .385, .088), (-1, .085, .385, .10), (-1, -.055, .44, .055)): M.lathe("steel", (x, 0, z), [(r + .008, .105), (r + .006, .128), (r - .004, .14), (r - .02, .147), (0, .148)], (24, 14, 8)[d], None, s)
        M.box("dark", (-.115, 0, .66), (.19, .19, .13), .025); M.box("dark", (-.27, 0, .585), (.11, .15, .11), .012)
    for y in (.052, -.052)[:2 if d < 2 else 1]: T("chrome", [(.27, y, .60), (.33, y, .58), (.36, y, .44), (.30, y, .29), (.18, y * .8, .222), (.02, y * .35 - .02, .208), (-.08, -.055, .212)], .0185)
    T("chrome", [(-.07, -.05, .212), (-.18, -.09, .215), (-.29, -.15, .245)], .027); T("steel", [(-.295, -.152, .248), (-.42, -.17, .30), (-.65, -.185, .385)], (.056 if d > 1 else np.interp(np.linspace(0, 1, (9, 5)[d]), [0, .3, .5, 1], [.028, .055, .060, .055])))
    if d < 2: T("dark", [(-.65, -.185, .385), (-.69, -.187, .40)], .03); T("dark", [(-.075, .064, .464), (-.69, .064, .41)], .007); T("dark", [(-.075, .064, .396), (-.69, .064, .218)], .007); M.box("dark", (-.075, .09, .43), (.125, .05, .125), .03)
    # Bars, clocks, lamps, mudguards, number plate.
    T("dark", [(top[0] - .073, -.37, .985), (top[0] - .042, -.19, .984), (top[0] - .02, -.09, .97), (top[0] - .02, .09, .97), (top[0] - .042, .19, .984), (top[0] - .073, .37, .985)], .0115); T("dark", [(top[0] - .055, .255, .985), (top[0] - .074, .375, .985)], .0175, True)
    if d < 2: T("silver", [(top[0] - .02, .24, 1.0), (top[0] + .012, .30, .983), (top[0] + .0, .375, .98)], .007, True); T("dark", [(top[0] - .02, .20, 1.), (top[0] + .07, .10, .93), (top[0] + .05, .05, .78)], .0045, True)
    mirrors(M, (top[0] - .03, .22, 1.0), (top[0] + .02, .318, 1.085), d); c = axis(.815) + .165
    if d < 3: M.box("dark", (c - .06, 0, .815), (.12, .165, .165), .05, n=2 if d == 0 else 1); M.box("dark", (c - .075, 0, .955), (.05, .15, .085), .015); shell(M, "paint", [(c - .06, .09, .885, 1.0), (c - .02, .075, .88, .965), (c + .005, .045, .88, .925)], d, 2.4, (16, 10, 6)); guard(M, "paint", F, .319, .068, 18, 148, d); guard(M, "dark", B, .345, .075, 48, 125, d)
    lamps(M, (-.925, 0, .815), (c, 0, .815), ((c - .04, .165, .775), (-.885, .15, .735)), d)
    if d < 3: M.box("dark", (-.86, 0, .70), (.03, .07, .17), .006); M.box("dark", (-.948, 0, .565), (.008, .238, .133)); M.box("white", (-.954, 0, .565), (.004, .23, .125)); M.box("reflector", (-.95, 0, .478), (.01, .08, .03))
    return M
def scooter(d):
    M = Mesh(); F, B = (.65, .235), (-.65, .235); n = (12, 8, 5, 3)[d]; T = lambda mat, p, r, mirror=False, k=4: tube(M, mat, curve(p, (k, 2, 1, 1)[d]) if len(p) > 2 else p, r, n, mirror); cast(M, F, .235, .10, .165, True, d, .095); cast(M, B, .235, .11, .165, False, d, 0)
    fork(M, F, np.radians(26), .075, .60, d, .022); T("dark", [(.50, 0, .55), (.315, 0, .97)], .03)
    # Leg shield, floor and the body under the seat: one flowing piece on each side of the feet.
    shell(M, "paint", [(.34, .135, .70, .93), (.40, .20, .42, .92), (.46, .20, .35, .86), (.53, .15, .40, .78), (.60, .085, .50, .68)], d, 2.6); shell(M, "dark", [(.31, .16, .42, .84), (.355, .175, .36, .86)], d, 3., (20, 12, 7, 5))
    shell(M, "dark", [(-.12, .15, .20, .305), (.10, .17, .20, .30), (.32, .17, .22, .31), (.42, .14, .28, .40)], d, 4., (20, 12, 7, 5), (2, 1, 1, 1)); shell(M, "paint", [(-.06, .11, .28, .66), (-.16, .16, .27, .70), (-.34, .185, .34, .715), (-.56, .175, .44, .74), (-.76, .12, .56, .76), (-.88, .06, .66, .76)], d, 2.8)
    shell(M, "dark", [(-.03, .075, .69, .745), (-.12, .125, .69, .765), (-.28, .15, .70, .765), (-.40, .14, .715, .79), (-.56, .13, .73, .805), (-.74, .085, .75, .80)], d, 3.); T("silver", [(-.60, .13, .775), (-.78, .14, .815), (-.90, .06, .82)], .011, True)
    # Engine beside the rear wheel, silencer on the right.
    M.box("steel", (-.44, .105, .25), (.46, .10, .15), .04); M.box("dark", (-.52, .155, .26), (.24, .02, .12), .01); T("steel", [(-.40, -.13, .24), (-.52, -.15, .26), (-.80, -.155, .32)], (.050 if d > 1 else np.interp(np.linspace(0, 1, (9, 5)[d]), [0, .15, .85, 1], [.03, .055, .055, .04])))
    if d < 3: M.box("dark", (-.60, -.195, .30), (.26, .012, .07), .005); T("silver", [(-.65, .16, .25), (-.60, .15, .55)], .016); guard(M, "paint", F, .262, .062, 22, 155, d); guard(M, "dark", B, .265, .065, 60, 178, d)
    # Bars in a housing, lamps, number plate.
    shell(M, "paint", [(.24, .10, .94, 1.0), (.29, .13, .93, 1.035), (.36, .11, .92, 1.03), (.41, .06, .94, 1.0)], d, 2.4, (20, 12, 7, 5)); T("dark", [(.30, .10, .985), (.27, .22, .985), (.235, .345, .975)], .012, True); T("dark", [(.262, .245, .983), (.235, .345, .975)], .018, True)
    if d < 2: T("silver", [(.31, .19, .99), (.315, .26, .975), (.285, .34, .97)], .007, True)
    mirrors(M, (.30, .17, 1.0), (.33, .275, 1.135), d); lamps(M, (-.925, 0, .71), (.442, 0, .972), ((.555, .13, .66), (-.86, .10, .68)), d, .05)
    if d < 3: M.box("dark", (-.885, 0, .58), (.02, .07, .16), .006); M.box("dark", (-.918, 0, .50), (.008, .238, .133)); M.box("white", (-.924, 0, .50), (.004, .23, .125)); M.box("reflector", (-.92, 0, .418), (.01, .08, .028))
    return M
# ---- helmets, round the head of somebody 1.76 m tall who stands at the origin
HEAD = np.float64([.050, 0, 1.655])
def surface(turn, z, grow=0.):
    """The shell of the full helmet: `turn` from the front, z from its middle."""
    v = np.clip(np.abs(z) / .146, 0, 1); r = np.sqrt(np.maximum(0, 1 - v ** 2.3)); c, s = np.cos(turn), np.sin(turn); a, b = np.maximum(0, c), np.maximum(0, -c); y = .128 * r * s; x = np.where(c > 0, .150, .158) * r * c; step = lambda lo, hi: (lambda t: t * t * (3 - 2 * t))(np.clip((z - lo) / (hi - lo), 0, 1))
    x = x + .034 * step(0, -.075) * a ** 2; low = step(-.03, -.12); y = y * (1 + .12 * low); x = x * (1 + .10 * low * a ** 2 + .02 * low * b) - .016 * b ** 3 * np.exp(-((z - .045) / .035) ** 2); N = np.stack([x / .155 ** 2, y / .128 ** 2, np.maximum(-.2, z) / .146 ** 2 * .9], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9; return HEAD + np.stack([x, y, z], -1) + N * grow
def helmet(colour, full, d):
    M = Mesh(); a = np.linspace(0, 2 * np.pi, (37, 21, 13, 9)[d])
    z = np.float64(([-.118, -.108, -.085, -.055, -.03, -.005, .022, .052, .075, .098, .118, .133, .143, .1459], [-.118, -.085, -.03, .022, .075, .118, .143, .1459], [-.118, -.03, .05, .11, .1459], [-.118, .02, .1459])[d]) if full else np.linspace(.0, .1459, (10, 6, 4, 3)[d]) ** 1.
    at = lambda z, g=0.: surface(a[None], z[:, None] * np.ones_like(a)[None], g); drop = lambda P: P if full else P - np.float64([0, 0, 1]) * (.055 * np.maximum(0, -np.cos(a)) + .02 * np.abs(np.sin(a)))[None, :, None] * np.linspace(1, 0, len(P))[:, None, None]; P = drop(at(z)); M.grid(colour, P, mirror=False, flip=True)
    rim = P[0]; inner = HEAD + (rim - HEAD) * [.84, .84, 1] + [0, 0, .012]; M.grid("dark", np.stack([inner + [0, 0, .05], inner, rim]), mirror=False, flip=True)
    if full: t = np.linspace(-1.15, 1.15, (17, 9, 5, 3)[d]); h = np.linspace(-.036, .056, (5, 3, 2, 2)[d]); V = surface(t[None], h[:, None] * np.ones_like(t)[None], .005 if d < 2 else .012); M.grid("gloss", V, mirror=False, flip=True)
    elif d < 3: t = np.linspace(-.95, .95, (13, 7, 5)[d]); e = surface(t, np.zeros_like(t) + .012, .002); M.grid("dark", np.stack([e, e + np.stack([.045 * np.cos(t), .03 * np.sin(t), -.012 + 0 * t], -1)]), mirror=False); M.grid("dark", np.stack([e, e + np.stack([.045 * np.cos(t), .03 * np.sin(t), -.012 + 0 * t], -1)]) - [0, 0, .001], mirror=False, flip=True)
    return M
MODELS = dict(bike=(lambda d: bicycle("bike", d), 19), motorbike=(motorbike, 18), scooter=(scooter, 18), helmet_0=(lambda d: helmet("white", True, d), 13), helmet_1=(lambda d: helmet("red", True, d), 13), helmet_2=(lambda d: helmet("blue", False, d), 13), helmet_3=(lambda d: helmet("white", False, d), 13))
def work(name):
    out = []
    for d in range(4):
        L = []
        for m, P, F, w in MODELS[name][0](d).parts: N = cars.normals(P, F); k = np.arange(F.size).reshape(-1, 3); V = np.c_[np.round(P[F].reshape(-1, 3), 5), np.round(np.reshape(N, (-1, 3)), 3)]; U, inv = np.unique(V, axis=0, return_inverse=True); f = inv.reshape(-1, 3); n = U[:, 3:] / np.linalg.norm(U[:, 3:], axis=1, keepdims=True); L.append((m, w, U[:, :3], n, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]))
        kinds = {}
        for m, w, P, N, F in L: o = kinds.setdefault((m, w), [[], [], [], 0]); o[0].append(P); o[1].append(N); o[2].append(F + o[3]); o[3] += len(P)
        out.append(((0., .008, .03, .08)[d], [(m, w, np.concatenate(o[0]), np.concatenate(o[1]), cars.clusters(np.concatenate(o[0]), np.concatenate(o[2]))) for (m, w), o in kinds.items()]))
    return out
if __name__ == "__main__": cars.CLASS.update({k: v[1] for k, v in MODELS.items()}); cars.write(__file__.replace("\\", "/").rsplit("/", 2)[0] + "/src/two_wheels.bin", list(MODELS), work, seats=(0., 0., 0., 0.))

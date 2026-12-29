"""Builds src/bike.bin: a city bicycle without its rider, in the same layout as cars.bin. Usage: py tools/bike.py
The rider and the cranks, which move, are put on it by src/figures.rs. Places in metres: x forward, y left, z up, origin between the wheels on the road."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cars
from cars import Mesh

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
def work(name):
    L = [cars.level(bicycle(name, d)) for d in range(4)]
    return [(e, [(m, w, P, N, cars.clusters(P, F)) for m, w, P, N, F in q]) for e, q in zip((0., .008, .03, .08), L)]
if __name__ == "__main__": cars.CLASS["bike"] = 19; cars.SEATS["bike"] = (0., 0., 0., 0.); cars.write(__file__.replace("\\", "/").rsplit("/", 2)[0] + "/src/bike.bin", ["bike"], work)

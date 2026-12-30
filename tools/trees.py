"""Grows the trees: python tools/trees.py ASSETS [OUT] [names]   ->  assets/detail.lsp
ASSETS holds textures/<bark> of Poly Haven and acg/LeafSet009, LeafSet010 of ambientCG (all CC0). Needs numpy, scipy, opencv."""
import os, sys
from multiprocessing import Pool
import cv2, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from detail import ALPHA, TWO_SIDED, NOTEX, Detail, encode
SRC = sys.argv[1] if len(sys.argv) > 1 else "."
# height, height of the lowest branches, width of the crown, its shape (share of the width at five heights), radius of the trunk, bark, leaf, length of a sprig, sprigs, how far branches hang, colour of the leaves
KINDS = dict(
    plane=(13.5, 4.4, 10.0, (.55, .95, 1., .85, .40), .24, "japanese_sycamore", "maple", .62, 9000, .10, (.80, .92, .62)),
    maple=(11.0, 3.6, 8.6, (.60, 1., .98, .74, .30), .19, "bark_brown_02", "maple", .54, 9500, .04, (.82, .80, .55)),
    linden=(12.5, 3.6, 7.6, (.75, 1., .88, .62, .22), .21, "japanese_camphor_bark", "oval", .50, 9500, .10, (.80, .95, .62)),
    zelkova=(12.5, 3.9, 11.0, (.30, .62, .92, 1., .60), .23, "japanese_zelkova_bark", "small", .50, 10000, .06, (.74, .92, .60)),
    cherry=(7.6, 2.5, 7.6, (.55, .92, 1., .85, .45), .15, "sakura_bark", "long", .46, 7000, .10, (.84, .90, .60)),
    camphor=(12.0, 3.7, 11.5, (.70, 1., 1., .84, .45), .30, "japanese_camphor_bark", "small", .48, 10500, .06, (.60, .84, .50)),
    willow=(9.8, 3.3, 9.0, (.80, 1., .96, .80, .40), .24, "bark_willow", "narrow", .62, 8500, .95, (.92, 1., .66)),
    pine=(13.5, 5.6, 7.0, (.80, 1., .82, .60, .28), .20, "pine_bark", "needle", .42, 9000, -.05, (.70, .86, .62)),
    gum=(13.0, 4.8, 7.4, (.55, .85, 1., .88, .50), .18, "eucalyptus_bark", "narrow", .50, 7500, .40, (.86, .96, .84)),
    palm=(9.5, 8.6, 5.6, None, .17, "palm_tree_bark", "frond", 0, 0, 0, (.80, .94, .60)))
def rgba(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGBA)
def photos(n):
    """The leaves of a set, each cut out, stem down."""
    d = f"{SRC}/acg/{n}/{n}_1K-JPG_"; i = rgba(d + "Color.jpg"); i[..., 3] = cv2.imread(d + "Opacity.jpg", 0); k, _, box, _ = cv2.connectedComponentsWithStats((i[..., 3] > 127).astype(np.uint8)); out = []
    for x, y, w, h, area in box[1:]:
        if area > 15000: out.append(i[max(y - 3, 0):y + h + 3, max(x - 3, 0):x + w + 3])
    return out
def leaves(kind):
    if kind == "maple": return [(l, 1.) for l in photos("LeafSet010")]
    return [(l, dict(oval=1., small=.72, long=.62, narrow=.24)[kind]) for l in photos("LeafSet009")]
def over(c, l):
    a = l[..., 3:] / 255.; c[..., :3] = c[..., :3] * (1 - a) + l[..., :3] * a; c[..., 3:] = np.maximum(c[..., 3:], l[..., 3:])
def ink(c, p, colour, w=0):
    """A line of width w through p, or p filled."""
    p = np.float32(p); lo = np.maximum(np.floor(p.min(0)).astype(int) - w - 2, 0); hi = np.minimum(np.ceil(p.max(0)).astype(int) + w + 3, c.shape[1::-1])
    if (hi <= lo).any(): return
    a = np.zeros(hi[::-1] - lo[::-1], np.uint8); q = [np.int32((p - lo) * 16)]
    if w: cv2.polylines(a, q, False, 255, w, cv2.LINE_AA, 4)
    else: cv2.fillPoly(a, q, 255, cv2.LINE_AA, 4)
    over(c[lo[1]:hi[1], lo[0]:hi[0]], np.dstack([np.full(a.shape + (3,), colour, np.float32), a]))
def sprig(kind, r, size, sets):
    """One twig with leaves, growing up from the middle of the lower edge."""
    c = np.zeros((size, size, 4), np.float32); bend = r.uniform(-.12, .12); t = np.linspace(0, 1, 24); path = np.c_[.5 + bend * t ** 2, 1 - .80 * t] * size; wood = np.float32([92, 74, 50])
    if kind == "needle":
        for _ in range(620):
            u = r.beta(1.6, 1.); b = path[int(u * 23)]; a = r.uniform(-1.25, 1.25) * (1.05 - .5 * u); q = size * r.uniform(.16, .27); e = b + q * np.array([np.sin(a), -np.cos(a)]); ink(c, [b, (b + e) / 2 + r.normal(0, size * .006, 2), e], np.float32([78, 104, 52]) * r.uniform(.55, 1.35), 2)
        ink(c, path, wood, 5); return c
    ink(c, path, wood, max(size // 110, 2)); n = dict(maple=11, oval=15, small=26, long=17, narrow=30)[kind]; long = dict(maple=.36, oval=.31, small=.19, long=.31, narrow=.30)[kind]
    for k in range(n):
        u = (k + .6) / n; b = path[int(u * 23)]; l, thin = sets[r.integers(len(sets))]; h, w = l.shape[:2]; s = size * long * r.uniform(.72, 1.1) * (1.08 - .35 * abs(u - .45)) / h; a = (1 if k % 2 else -1) * r.uniform(.45, 1.25) * (1 - .75 * u ** 3) + bend; fold = r.uniform(.62, 1.) * thin
        A = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([s * fold * (1 if r.random() < .5 else -1), s]); at = b - A @ np.array([w / 2, h - 3.]); q = cv2.warpAffine(l, np.c_[A, at], (size, size), flags=cv2.INTER_AREA).astype(np.float32); q[..., :3] *= r.uniform(.66, 1.12) * (1 + r.normal(0, .035, 3)); c[..., :3] *= 1 - .30 * cv2.resize(cv2.GaussianBlur(cv2.resize(q[..., 3], (size // 8, size // 8), interpolation=cv2.INTER_AREA), (0, 0), 1.4), (size, size))[..., None] / 255; over(c, q)
    return c
def frond(r, size=1024):
    """Half a palm leaf: the middle rib along the left edge, its tip above."""
    c = np.zeros((size, size, 4), np.float32)
    for k in range(66):
        u = (k + .5) / 66; y = size * (1 - .97 * u); long = size * .93 * np.sin(np.pi * np.clip(.13 + .84 * u, 0, 1)) ** .7; a = .32 + .75 * u; w = size * .0075 * (1.2 - .5 * u); t = np.linspace(0, 1, 9)[:, None]; m = np.array([0, y]) + long * t * [np.cos(a), -np.sin(a)] + t ** 2 * [0, long * .16]; n = np.array([np.sin(a), np.cos(a)]); g = np.r_[m + n * w * (1 - t ** 2), (m - n * w * (1 - t ** 2))[::-1]]; ink(c, g, np.float32([96, 124, 54]) * r.uniform(.72, 1.2))
    ink(c, [(3, size), (3, 0)], np.float32([140, 138, 84]), 9); return c
def picture(kind, tint, seed):
    r = np.random.default_rng(seed)
    if kind == "frond": c = frond(r)
    else:
        big = 1024; sets = None if kind == "needle" else leaves(kind); v = [sprig(kind, r, big, sets) for _ in range(4)]; c = np.vstack([np.hstack(v[:2]), np.hstack(v[2:])]); w = c[..., 3:] + 1e-3; c = np.dstack([c[..., :3] * w, w]).reshape(big, 2, big, 2, 4).mean((1, 3)); c[..., :3] /= c[..., 3:]
    m = c[..., 3] < 60; grey = c[..., :3] @ np.float32([.3, .6, .1]); c[..., :3] = (c[..., :3] * .8 + grey[..., None] * .2) * tint; c[m, :3] = c[~m, :3].mean(0); return np.clip(c, 0, 255).astype(np.uint8)
def outlines(pic):
    """The tightest four-sided shape around each sprig of the picture: (lower and upper end, left and right side at both), as shares of its quarter. Rays test every empty bit of a card."""
    n = len(pic) // 2; out = []
    for k in range(4):
        a = pic[k // 2 * n:(k // 2 + 1) * n, k % 2 * n:(k % 2 + 1) * n, 3][::-1] > 100; rows = np.flatnonzero(a.sum(1) > 1); lo, hi = rows[0], rows[-1]; t = (rows - lo) / max(hi - lo, 1); L = np.array([np.flatnonzero(a[i])[0] for i in rows]); R = np.array([np.flatnonzero(a[i])[-1] + 1 for i in rows]); ends = []
        for e, s in ((L, 1), (R, -1)): b = np.linspace(-n, n, 201); c = (s * e[None] - b[:, None] * t[None]).min(1); j = (c + b / 2).argmax(); ends += [s * c[j] - s, s * (c[j] + b[j]) - s]
        out.append(np.clip(np.float64([lo - 1, hi + 2, *ends]) / n, 0, 1))
    return np.array(out)
def grow(name, seed):
    """A skeleton: places, parents, radii. Branches reach for points spread through the crown, each point drawing the nearest wood."""
    H, low, W, shape, R, _, _, _, _, hang, _ = KINDS[name]; r = np.random.default_rng(seed); step = .20; q = r.uniform([-.5, -.5, 0], [.5, .5, 1], (60000, 3)); lean = r.normal(0, .035, 2); ang = np.arctan2(q[:, 1], q[:, 0]); lump = 1 + .13 * np.sin(3 * ang + 5 * q[:, 2] + r.uniform(0, 6)) + .08 * np.sin(5 * ang - 9 * q[:, 2] + r.uniform(0, 6)); rad = np.hypot(q[:, 0], q[:, 1]) * 2; lim = np.interp(q[:, 2], np.linspace(0, 1, 5), shape) * lump
    q = q[(rad < lim) & (r.random(len(q)) < .25 + .75 * (rad / lim) ** 2)]; a = np.c_[q[:, :2] * W, low + q[:, 2] * (H - low)]
    if name == "pine": f = np.round(q[:, 2] * 7) / 7; a = a[np.abs(q[:, 2] - f) < .035]                              # whorls with air between them
    a = a[:2600]; a[:, :2] += lean * a[:, 2:]; P = [np.zeros(3)]; par = [-1]; way = np.array([*lean, 1.]); wob = r.normal(0, .03, (200, 2))
    top = {"zelkova": .34, "camphor": .42, "cherry": .36, "plane": .62, "willow": .52, "maple": .6}.get(name, .93) * H
    while P[-1][2] < top: k = len(P); w = way + [*wob[k // 5], 0]; P.append(P[-1] + step * w / np.linalg.norm(w)); par.append(k - 1)
    alive = np.ones(len(a), bool); heads = {}
    for it in range(170):
        A = a[alive]
        if not len(A): break
        N = np.array(P); d, i = cKDTree(N).query(A); low_ones = N[i][:, 2] < low * .82; ok = (d < (30 if it < 6 else 5)) & ~low_ones
        if low_ones.any(): up = np.flatnonzero(N[:, 2] >= low * .82); d2, i2 = cKDTree(N[up]).query(A[low_ones]); i[low_ones] = up[i2]; d[low_ones] = d2; ok |= low_ones
        if not ok.any(): break
        near = cKDTree(N); s = np.zeros((len(N), 3)); np.add.at(s, i[ok], (A[ok] - N[i[ok]]) / d[ok][:, None]); new = 0
        for k in np.unique(i[ok]):
            p = N[k]; old = p - N[par[k]] if par[k] >= 0 else way; v = s[k] / (np.linalg.norm(s[k]) + 1e-9) + .55 * old / np.linalg.norm(old) + r.normal(0, .16, 3) + [0, 0, .10]; v /= np.linalg.norm(v); key = (int(k), *np.round(v, 1))
            if heads.get(int(k), 0) >= 3 or near.query(p + step * v)[0] < step * .5: continue
            heads[int(k)] = heads.get(int(k), 0) + 1; P.append(p + step * v); par.append(int(k)); new += 1
        if not new: break
        D, _ = cKDTree(np.array(P)).query(a); alive &= D > step * 1.7
    P, par = np.array(P), np.array(par); kids = np.bincount(par[1:], minlength=len(P)); tips = (kids == 0).astype(float)
    for k in range(len(P) - 1, 0, -1): tips[par[k]] += tips[k]
    rad = np.maximum(R * (tips / tips[0]) ** .46, .0045)
    for _ in range(3): S = P.copy(); m = np.arange(1, len(P)); c = np.zeros_like(P); n = np.zeros(len(P)); np.add.at(c, par[m], P[m] * tips[m, None]); np.add.at(n, par[m], tips[m]); o = np.flatnonzero((par >= 0) & (n > 0)); P[o] = .5 * S[o] + .25 * S[par[o]] + .25 * c[o] / n[o, None]
    if hang > .3:                                                               # thin twigs hang
        reach = np.zeros(len(P))
        for k in range(1, len(P)): reach[k] = reach[par[k]] + step if rad[k] < .02 else 0
        P[:, 2] -= hang * .16 * reach ** 1.6; P[:, 2] = np.maximum(P[:, 2], np.minimum(low * .55, P[:, 2] + 9) * (rad < .02))
    rad *= 1 + .55 * np.exp(-P[:, 2] / .28); return P, par, rad, tips
def chains(P, par, tips):
    """Paths from a fork to a tip, always along the thicker child."""
    kids = [[] for _ in P]
    for k in range(1, len(P)): kids[par[k]].append(k)
    out, todo = [], [(0, None)]
    while todo:
        k, before = todo.pop(); c = [] if before is None else [before]
        while True:
            c.append(k); s = sorted(kids[k], key=lambda j: -tips[j])
            if not s: break
            todo += [(j, k) for j in s[1:]]; k = s[0]
        out.append(c)
    return out
def tubes(P, rad, paths, least, every, sides, scale):
    V, N, U, F, n = [], [], [], [], 0
    for c in paths:
        body = c[1:] if len(c) > 1 and c[0] != 0 else c
        if rad[body[0]] < least or len(c) < 2: continue
        keep = [i for i in range(len(c)) if i % every == 0 or i == len(c) - 1 or i == 1]; c = [c[i] for i in keep if i < 2 or rad[c[i]] >= least * .7]
        if len(c) < 2: continue
        p, q = P[c], rad[c].copy(); q[0] = min(q[0], q[1] * 1.25) if c[0] != 0 else q[0]; q[-1] *= .5; d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; m = 3 if q[1] < .012 else min(sides, 4) if q[1] < .03 else min(sides, 7) if q[1] < .09 else sides
        x = np.cross(d[0], [0, 1, .3]); x /= np.linalg.norm(x); along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; turn = max(1, round(2 * np.pi * q[1] / scale)) if q[1] > .05 else .5; a = np.arange(m + 1) / m * 2 * np.pi
        for k in range(len(p)):
            x = x - d[k] * (x @ d[k]); x /= np.linalg.norm(x); y = np.cross(d[k], x); o = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y; V.append(p[k] + o * q[k]); N.append(o); U.append(np.c_[a / (2 * np.pi) * turn, np.full(m + 1, along[k] / scale)])
            if k: b = n + (k - 1) * (m + 1); j = np.arange(m); t = b + m + 1; F.append(np.stack([np.c_[b + j, b + j + 1, t + j + 1], np.c_[b + j, t + j + 1, t + j]], 1).reshape(-1, 3))
        n += len(p) * (m + 1)
    return np.concatenate(V), np.concatenate(N), np.concatenate(U), np.concatenate(F)
def sprigs(name, P, par, rad, seed):
    """A card for each sprig: corners, normals; near ones follow each other."""
    H, low, W, _, _, _, _, size, count, hang, _ = KINDS[name]; r = np.random.default_rng(seed + 9); thin = np.flatnonzero((rad < .019) & (par >= 0) & (P[:, 2] > low * .6)); kids = np.bincount(par[1:], minlength=len(P)); w = np.where(kids[thin] == 0, 5., 1.); k = r.choice(thin, count, p=w / w.sum()); t = r.random((count, 1)); at = P[par[k]] * (1 - t) + P[k] * t
    mid = np.array([*(P[thin].mean(0)[:2]), low + (H - low) * .38]); out = at - mid; out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9; d = P[k] - P[par[k]]; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    up = d * .7 + out * .45 + r.normal(0, .55, (count, 3)) + [0, 0, .12 - 2.2 * max(hang - .2, 0)]; up /= np.linalg.norm(up, axis=1, keepdims=True); face = r.normal(0, .55, (count, 3)) + out * .5 + [0, 0, .75 if hang < .3 else .1]; side = np.cross(up, face); side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9; s = size * r.uniform(.75, 1.2, (count, 1))
    n = out * .75 + np.cross(side, up) * .5; n /= np.linalg.norm(n, axis=1, keepdims=True); order = np.arange(count); return at, up * s, side * s * .5, n, r.integers(0, 4, count)
def cards(L, n, grow_by, box, rows=1):
    at, up, side, nor, pick = (x[:n] for x in L); q = np.round((at - at.min(0)) / np.maximum(np.ptp(at, 0), 1e-6) * 63).astype(np.int64); code = sum(((q[:, a] >> b) & 1) << (3 * b + a) for a in range(3) for b in range(6)); o = np.argsort(code); at, up, side, nor, pick = at[o], up[o] * grow_by, side[o] * grow_by, nor[o], pick[o]; at = at - up * .5 * (1 - 1 / grow_by) - nor * np.linalg.norm(up, axis=1, keepdims=True) * .35 * (1 - 1 / grow_by)
    bend = -nor * np.linalg.norm(up, axis=1, keepdims=True) * .10; V, U = [], []
    for v in range(rows + 1):
        f = v / rows
        for sd in (-1, 1): e = box[pick]; h = (e[:, 0] + (e[:, 1] - e[:, 0]) * f)[:, None]; i = 2 if sd < 0 else 4; w = (e[:, i] + (e[:, i + 1] - e[:, i]) * f)[:, None]; V.append(at + up * h + side * (w * 2 - 1) + bend * (f * f * 1.2 + (1 if rows > 1 else 0) * .3)); U.append(np.c_[(pick % 2 + w[:, 0]) / 2, (pick // 2 + 1 - h[:, 0]) / 2])
    m = 2 * (rows + 1); V, U = np.stack(V, 1).reshape(-1, 3), np.stack(U, 1).reshape(-1, 2); b = np.arange(len(at))[:, None, None] * m; F = b + np.array([[2 * k + i for i in t] for k in range(rows) for t in ((0, 1, 3), (0, 3, 2))]); return V, np.repeat(nor, m, 0), U, F.reshape(-1, 3)
def palm(seed):
    H, low, W, _, R, *_ = KINDS["palm"]; r = np.random.default_rng(seed); n = 34; z = np.linspace(0, low, n); P = np.c_[.55 * (z / low) ** 2, .12 * np.sin(z * .5), z]; rad = R * (1 - .30 * z / low) * (1 + .45 * np.exp(-z / .3)) * (1 + .05 * (np.arange(n) % 2)); lods = []
    F = [(r.uniform(0, 6.28), e, W / 2 * r.uniform(.85, 1.1)) for e in np.r_[np.linspace(1.35, -.10, 30), np.linspace(-.5, -1.1, 9)]]
    for err, every, sides, seg, take in ((0., 1, 14, 9, 1), (.02, 2, 9, 5, 1), (.06, 4, 6, 3, 1), (.16, 8, 4, 2, 2), (.4, 16, 3, 1, 3)):
        w = tubes(P, rad, [list(range(n))], 0, every, sides, .8); V, N, U, I = [], [], [], []
        for a, e, long in F[::take]:
            h = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-h[1], h[0], 0]); t = np.linspace(0, 1, seg + 1); el = e - 1.45 * t ** 1.3; mid = (el[1:] + el[:-1]) / 2; p = P[-1] + np.vstack([np.zeros(3), np.cumsum((np.cos(mid)[:, None] * h + np.sin(mid)[:, None] * [0, 0, 1]) * long / seg, 0)])
            for sd in (1, -1):
                b = sum(map(len, V)); up = -np.sin(el)[:, None] * h + np.cos(el)[:, None] * [0, 0, 1]; out = p + s * sd * long * .20 * take ** .5 + up * long * .085; V.append(np.stack([p, out], 1).reshape(-1, 3)); N.append(np.repeat(up * .8 + s * sd * -.3 + [0, 0, .3], 2, 0)); U.append(np.stack([np.c_[np.full(seg + 1, .003), 1 - t * .99 - .005], np.c_[np.full(seg + 1, .997), 1 - t * .99 - .005]], 1).reshape(-1, 2)); k = np.arange(seg)[:, None] * 2 + b; I.append(np.stack([k + [0, 1, 3], k + [0, 3, 2]], 1).reshape(-1, 3))
        N = np.concatenate(N); N /= np.linalg.norm(N, axis=1, keepdims=True); lods.append((err, [("wood", *w), ("leaf", np.concatenate(V), N, np.concatenate(U), np.concatenate(I))]))
    return lods
def tree(name, box):
    seed = sum(map(ord, name))
    if name == "palm": return palm(seed)
    P, par, rad, tips = grow(name, seed); C = chains(P, par, tips); L = sprigs(name, P, par, rad, seed); n = len(L[0]); lods = []
    for err, least, every, sides, share in ((0., 0., 1, 14, 1.), (.02, .009, 2, 9, .52), (.06, .022, 3, 6, .24), (.16, .05, 5, 4, .09), (.4, .11, 9, 3, .035)):
        k = int(n * share); lods.append((err, [("wood", *tubes(P, rad, C, least, every, sides, .8)), ("leaf", *cards(L, k, (1 / share) ** .40, box, 2 if share == 1 else 1))]))
    return lods
def turf(seed):
    """A patch of lawn, 2 m by 2 m, of single blades without a picture: three greens and some straw."""
    r = np.random.default_rng(900 + seed); n = 3600; xy = r.uniform(-1, 1, (n, 2)); clump = r.uniform(-1, 1, (14, 2)); near = np.exp(-((np.linalg.norm(xy[:, None] - clump, axis=2) / .16) ** 2)).max(1); h = r.uniform(.035, .075, n) * (1 + .75 * near); w = r.uniform(.0030, .0055, n); yaw = r.uniform(0, 6.28, n); lean = r.uniform(.15, .75, n); kind = np.where(r.random(n) < .10, 3, r.integers(0, 3, n)); lods = []
    for err, share in ((0., 1.), (.006, .5), (.014, .2), (.035, .07), (.09, .02)):
        k = int(n * share); wide = w[:k] * share ** -.72; rows = 2 if share == 1 else 1; f = np.c_[np.cos(yaw[:k]), np.sin(yaw[:k]), np.zeros(k)]; sd = np.c_[-f[:, 1], f[:, 0], np.zeros(k)] * wide[:, None]; at = np.c_[xy[:k], np.full(k, -.005)]; H = (h[:k] * (1 + .25 * (1 - share)))[:, None]; up = np.array([0, 0, 1.]); tip = at + H * (up + f * lean[:k, None])
        if rows == 2: mid = at + H * (.55 * up + f * lean[:k, None] * .28); V = np.stack([at - sd, at + sd, mid - sd * .8, mid + sd * .8, tip], 1); T = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]])
        else: V = np.stack([at - sd, at + sd, tip], 1); T = np.array([[0, 1, 2]])
        m = V.shape[1]; N = np.repeat(up + f * -.45 + sd / wide[:, None] * .15, m, 0); N /= np.linalg.norm(N, axis=1, keepdims=True); order = np.lexsort((xy[:k, 0], np.floor(xy[:k, 1] * 4))); q = []
        for c in range(4): i = order[kind[order] == c]; q.append((c, V.reshape(-1, 3), N, np.zeros((k * m, 2)), (i[:, None, None] * m + T).reshape(-1, 3)))
        lods.append((err, q))
    return lods
def bark(n):
    """Colour, normals and roughness of a bark, packed, and its width over its height."""
    c, nn, a = [rgba(f"{SRC}/textures/{n}/{m}.jpg") for m in ("Diffuse", "nor_gl", "arm")]; fit = lambda x, k: cv2.resize(x, (k, k), interpolation=cv2.INTER_AREA)
    return encode(fit(c, 1024), "color"), encode(fit(nn, 1024), "normal"), encode(fit(a, 512), "data"), c.shape[1] / c.shape[0]
def leaf(name):
    pic = picture(KINDS[name][6], KINDS[name][10], list(KINDS).index(name))
    if os.environ.get("PICS"): cv2.imwrite(f"{os.environ['PICS']}/{name}.png", cv2.cvtColor(pic, cv2.COLOR_RGBA2BGRA))
    return encode(pic, "color"), outlines(pic)
def main():
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "detail.lsp"); names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(KINDS); D = Detail(); used = list(dict.fromkeys(KINDS[n][5] for n in names))
    with Pool(6) as pool: a, b = pool.map_async(leaf, names, 1), pool.map_async(bark, used, 1); pics, boxes = zip(*a.get()); made = pool.starmap(tree, zip(names, boxes), 1); barks = dict(zip(used, b.get()))
    wood = {n: D.material(9, tex=(D.texture(c, "color"), D.texture(nn, "normal"), D.texture(a, "data")), metal=0.) for n, (c, nn, a, _) in barks.items()}
    for n, lods, pic in zip(names, made, pics):
        b = KINDS[n][5]; m = dict(wood=wood[b], leaf=D.material(9, ALPHA | TWO_SIDED, rough=.62, metal=0., cutoff=.5, tex=(D.texture(pic, "color"), NOTEX, NOTEX)))
        D.mesh("tree_" + n, [(e, [(m[k], P, N, U * [1, barks[b][3]] if k == "wood" else U, I) for k, P, N, U, I in q]) for e, q in lods])
    green = [D.material(10, TWO_SIDED, tint=c, rough=.7, metal=0.) for c in ((.075, .125, .028), (.100, .150, .036), (.055, .100, .024), (.24, .21, .10))]
    for i in range(4): D.mesh(f"turf_{i}", [(e, [(green[c], *x) for c, *x in q]) for e, q in turf(i)])
    import folk, pickle; kept = os.environ.get("PEOPLE")                             # PEOPLE: what tools/folk.py made, to save its two minutes
    folk.add(D, SRC, pickle.load(open(kept, "rb")) if kept else folk.people())
    D.write(out)
if __name__ == "__main__": main()

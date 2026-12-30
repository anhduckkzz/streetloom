"""People in clothes that hang and fold. py -3.11 tools/folk.py OUT.npz [numbers]     Read by tools/trees.py, which puts them into assets/detail.lsp.
The standing bodies are those of the city pack (MakeHuman, CC0). Each gets a skeleton and one walk; garments are cut from a surface around the body with arms and legs apart, and fall over it while it walks (position based dynamics).
Sizes in metres for somebody 1.7636 m tall, x ahead, y left, z up. A step cycle has 16 poses, 1.45 m of way; pose 16 stands."""
import os, struct, sys
from multiprocessing import Pool
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
HERE = os.path.dirname(os.path.abspath(__file__)); PACK = os.path.join(HERE, "..", "assets", "city_hd.lsp"); FULL = 1.7636; POSES = 16
HIP, KNEE, ANKLE, SHOULDER, ELBOW, WRIST, NECK = map(np.array, ((.02, .10, .92), (.11, .12, .50), (-.05, .124, .12), (.01, .19, 1.39), (-.07, .235, 1.09), (.10, .26, .87), (.01, 0., 1.49)))      # joints of the left side, as in src/figures.rs
BEHIND = dict(knee=np.array([-.06, 0, 0]), ankle=np.array([-.08, 0, 0]))                       # the right leg of the pack's standing pose is that much further back
SKIN, HAIR, LEGS, SHIRT, EYES, REST = range(6)
smooth = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); over = lambda x, a, b: smooth((x - a) / (b - a)); unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def lean(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def yaw(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def flip(v, s): return v * [1, -1, 1] if s else v
# ---------------------------------------------------------------- bodies
def read(i):
    """Groups of the standing pose: [(part, material tint and roughness, P, N, triangles)], and how much larger than 1.7636 m."""
    mt = np.dtype([("sphere", "<f4", 4), ("cone", "<f4", 4), ("uv", "<f4", 4), ("v", "<u4"), ("t", "<u4"), ("counts", "<u4"), ("mat", "<u4")]); vt = np.dtype([("p", "<u2", 3), ("n", "i1", 2), ("uv", "<u2", 2), ("pad", "<u4")])
    with open(PACK, "rb") as f:
        f.seek(16); sec = [struct.unpack("<QQ", f.read(16)) for _ in range(8)]
        def g(k, a=0, n=None): f.seek(sec[k][0] + a); return f.read(sec[k][1] if n is None else n)
        M = g(0); o = M.index(f"ped_{i}_8\0".encode()); lo, ext = np.array(struct.unpack_from("<8f", M, o + 48)).reshape(2, 4)[:, :3]; first, count = struct.unpack_from("<II", M, o + 80); L = np.frombuffer(g(1, first * 64, count * 64), mt); mats = g(4); out, kinds = [], []
        for run in np.split(L, np.flatnonzero(np.diff(L["mat"])) + 1):
            m = int(run["mat"][0]); m in kinds or kinds.append(m); P, N, T, n = [], [], [], 0
            for c in run: nv, nt = int(c["counts"]) & 255, int(c["counts"]) >> 8; v = np.frombuffer(g(2, int(c["v"]) * 16, nv * 16), vt); t = np.frombuffer(g(3, int(c["t"]) * 4, nt * 4), "u1").reshape(-1, 4)[:, :3].astype(int); P.append(lo + v["p"] * ext / 65535); q = np.maximum(v["n"] / 127., -1); z = 1 - abs(q).sum(1); q = q - np.where(z < 0, -z, 0)[:, None] * np.where(q >= 0, 1, -1); N.append(unit(np.c_[q, z])); T.append(t + n); n += nv
            out.append([kinds.index(m), struct.unpack_from("<8f", mats, m * 64)[:5], np.concatenate(P), np.concatenate(N), np.concatenate(T)])
    k = max(p[2][:, 2].max() for p in out) / FULL
    for p in out: p[2] = p[2] / k
    return out, k
def weld(P, T, eps=3e-4):
    u, first, inv = np.unique(np.round(P / eps).astype(np.int64), axis=0, return_index=True, return_inverse=True); T = inv.reshape(-1)[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]; return P[first], T
def normals(P, T): n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros_like(P); [np.add.at(N, T[:, k], n) for k in range(3)]; return unit(N)
# ---------------------------------------------------------------- skeleton: 12 bones (trunk, skull, thigh, shin, foot, upper arm, forearm; left, then right)
def bone(r, a, b): return r, b - r @ a                                          # p -> R p + t
def between(a, b, pole, c, d, other):
    def axes(d, p): d = unit(d); p = unit(p - d * (p @ d)); return np.array([d, p, np.cross(d, p)])
    return bone(axes(d - c, other).T @ axes(b - a, pole), a, c)
def limb(a, b, c, start, end, old, new):
    l, m = np.linalg.norm(b - a), np.linalg.norm(c - b); d = end - start; far = np.clip(np.linalg.norm(d), abs(l - m) + 1e-3, .998 * (l + m)); u = unit(d); x = (far * far + l * l - m * m) / (2 * far); p = unit(new - u * (new @ u)); k = start + u * x + p * np.sqrt(max(l * l - x * x, 0)); e = start + u * far; bend = k - (start + e) / 2; bend = new if np.linalg.norm(bend) < .02 else bend
    return between(a, b, old, start, k, bend), between(b, c, old, k, e, bend), e
def bones(hips, trunk, head, ankle, foot, wrist, elbow, knee=np.array([1., 0, .1])):
    b = bone(trunk, np.array([HIP[0], 0, HIP[2]]), hips); at = lambda b, p: b[0] @ p + b[1]; out = [b, bone(head, NECK, at(b, NECK))]
    for s in (0, 1): u, l, e = limb(flip(HIP, s), flip(KNEE, s) + s * BEHIND["knee"], flip(ANKLE, s) + s * BEHIND["ankle"], at((b[0], b[1]), flip(HIP, s)), ankle[s], np.array([1., 0, 0]), knee); out += [u, l, bone(lean(foot[s]), flip(ANKLE, s) + s * BEHIND["ankle"], e)]
    for s in (0, 1): u, l, _ = limb(flip(SHOULDER, s), flip(ELBOW, s), flip(WRIST, s), at(b, flip(SHOULDER, s)), at(b, wrist[s]), np.array([-1., 0, 0]), flip(elbow, s)); out += [u, l]
    return np.array([r for r, _ in out]), np.array([t for _, t in out])
STAND = bones(np.array([HIP[0], 0, HIP[2]]), np.eye(3), np.eye(3), [ANKLE, flip(ANKLE, 1)], (0, 0), [WRIST, flip(WRIST, 1)], np.array([-1., 0, 0]))
APART = bones(np.array([HIP[0], 0, HIP[2] - .03]), np.eye(3), np.eye(3), [np.array([-.03, .30, .13]), np.array([-.03, -.30, .13])], (0, 0), [np.array([.04, .62, 1.10]), np.array([.04, -.62, 1.10])], np.array([-1., .3, 0]))
ARMS = bones(np.array([HIP[0], 0, HIP[2]]), np.eye(3), np.eye(3), [ANKLE, flip(ANKLE, 1)], (0, 0), [np.array([.04, .62, 1.13]), np.array([.04, -.62, 1.13])], np.array([-1., .3, 0]))
def walk(phase, i=0):
    """Feet as the pack's old walk had them, so that nobody slides; `i` gives everybody a slightly different way to move."""
    r = np.random.default_rng(50 + i); swing, bend, tilt = r.uniform(.13, .20), r.uniform(.02, .06), r.uniform(.02, .05); G = np.arange(9) / 8; ankle, foot, wrist = [], [], []
    for s in (0, 1):
        f = (phase + .5 * s) % 1; x = np.interp(f, G, [.42, .239, .058, -.124, -.305, -.395, -.18, .216, .42]); z = np.interp(f, G, [0, 0, 0, 0, 0, .033, .1, .069, 0]); a = np.interp(f, G, [-.12, 0, 0, .025, .27, .65, .43, -.05, -.12]); sd = 1 - 2 * s
        ankle.append(np.array([x, sd * .089, z + abs(np.sin(a)) * .142]) + lean(a) @ np.array([-.05, 0, .12])); foot.append(a); c = np.cos(2 * np.pi * (f - .02)); wrist.append(np.array([.09 - swing * c, sd * (.255 - .02 * max(-c, 0)), .885 + bend * max(-c, 0) + .02 * c * c]))
    top = [np.sqrt(max(.828 ** 2 - (a[0] - .02) ** 2, .1)) + a[2] for a in ankle]; hz = min(.905, min(top)); w = 2 * np.pi * phase; hips = np.array([HIP[0], .018 * np.sin(w), hz])
    return bones(hips, yaw(-.07 * np.cos(w)) @ lean(tilt), lean(tilt * .3), ankle, foot, wrist, np.array([-1., .15, 0]))
def sleeves(p, T):
    """1 for points of an arm, 0 for the trunk: below the armpit they do not hang together."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, inv = np.unique(np.round(p / 3e-4).astype(np.int64), axis=0, return_inverse=True); inv = inv.reshape(-1); t = inv[T]; m = inv.max() + 1; z = np.zeros(m); z[inv] = p[:, 2]; y = np.zeros(m); y[inv] = abs(p[:, 1])
    for top in np.arange(1.36, 1.0, -.01):
        q = t[(z[t] < top).all(1)]; _, l = connected_components(coo_matrix((np.ones(3 * len(q)), (q.ravel(), np.roll(q, 1, 1).ravel())), (m, m)), directed=False); u = np.unique(q); size = np.bincount(l[u], minlength=l.max() + 1); mean = np.bincount(l[u], y[u], minlength=l.max() + 1) / np.maximum(size, 1); big = size > 25; least = np.full(l.max() + 1, 9.); np.minimum.at(least, l[u], y[u])
        if (big & (least > .07) & (mean > .13)).sum() >= 2: arm = (least > .07) & (mean > .13); return np.where(p[:, 2] < top, arm[l[inv]] * 1., -1.), top
    return np.full(len(p), -1.), 0.
def weights(part, p, T=None):
    """Of each point, how much each of the 12 bones moves it (as in src/figures.rs)."""
    W = np.zeros((len(p), 12)); y, z = abs(p[:, 1]), p[:, 2]; s = (p[:, 1] < 0).astype(int); n = np.arange(len(p)); head = np.ones(len(p)) if part in (HAIR, EYES) else np.zeros(len(p)) if part == LEGS else over(z, NECK[2] - .03, NECK[2] + .05)
    leg = 1 - over(z, HIP[2] - .10, HIP[2] + .06) if part == LEGS else np.zeros(len(p)) if part == SHIRT else (z < HIP[2] - .25) * (y < .22) * 1. if part == SKIN else (z < .6) * 1.; top = over(z, 1.30, 1.42); arm = np.where((part == SKIN) & (z < ELBOW[2] + .1) & (leg == 0), 1., over(y, .165 - .06 * top, .20 + .04 * top)) if part in (SKIN, SHIRT) else np.zeros(len(p))
    if part in (SHIRT, SKIN) and T is not None: known, at = sleeves(p, T); soft = over(z, at - .05, at + .03) if part == SHIRT else 0.; arm = np.where(known >= 0, known * (1 - soft) + arm * soft, arm)
    arm = np.where(leg > 0, 0, arm)
    left = over(p[:, 1], -.02, .02); low = 1 - over(z, KNEE[2] - .08, KNEE[2] + .08); ft = 1 - over(z, ANKLE[2] - .02, ANKLE[2] + .04)
    for k, sd in ((0, left), (1, 1 - left)): a = leg * sd * (1 - head); W[:, 2 + 3 * k] += a * (1 - low); W[:, 3 + 3 * k] += a * low * (1 - ft); W[:, 4 + 3 * k] += a * low * ft
    lo = 1 - over(z, ELBOW[2] - .06, ELBOW[2] + .06); W[n, 8 + 2 * s] += arm * (1 - lo) * (1 - head); W[n, 9 + 2 * s] += arm * lo * (1 - head); W[:, 0] += np.maximum(1 - leg - arm, 0) * (1 - head); W[:, 1] += head; return W / W.sum(1, keepdims=True)
def move(B, W, p, n=None):
    q = np.einsum("vb,vbi->vi", W, np.einsum("bij,vj->vbi", B[0], p) + B[1]); return q if n is None else (q, unit(np.einsum("vb,bij,vj->vi", W, B[0], n)))
# ---------------------------------------------------------------- garments
def tube(parts, lo, hi, step=.006, n=180):
    """Points and normals of a sack around a trunk. parts: (from height, to height, points); between them it is even."""
    a = np.arange(n) * 2 * np.pi / n; u = np.stack([np.cos(a), np.sin(a)]); z = np.arange(lo, hi, step); at, H = [], []
    for f, t, p in parts:
        for h in np.arange(f, t, .02): q = p[abs(p[:, 2] - h) < .02]; at.append(h); H.append((q[:, :2] @ u).max(0))
    H = np.array(H); H = gaussian_filter(np.array([np.interp(z, at, H[:, k]) for k in range(n)]).T, (.02 / step, 3), mode=("nearest", "wrap")); d = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / (4 * np.pi / n)
    return np.stack([H * u[0] - d * u[1], H * u[1] + d * u[0], np.broadcast_to(z[:, None], H.shape)], -1).reshape(-1, 3), np.broadcast_to(np.stack([u[0], u[1], 0 * a], -1), (len(z), n, 3)).reshape(-1, 3)
def shell(P, T, box, ease, blur, step=.011, more=None):
    """The surface `ease` metres around the body within a box, soft over `blur` metres."""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; r = np.random.default_rng(1); area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2; n = r.poisson(area / 2.2e-5) + 1; k = np.repeat(np.arange(len(T)), n); u = r.random((len(k), 2)); u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u); S = a[k] + (b - a)[k] * u[:, :1] + (c - a)[k] * u[:, 1:]; SN = unit(np.cross(b - a, c - a))[k]
    if more: S, SN = np.concatenate([S, more[0]]), np.concatenate([SN, more[1]])
    lo, hi = np.array(box); g = [np.arange(l, h, step) for l, h in zip(lo, hi)]; X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3); d, j = cKDTree(S).query(X, 6, distance_upper_bound=.09); far = ~np.isfinite(d[:, 0]); j = np.where(j == len(S), j[:, :1], j); j[far] = 0; side = np.einsum("vki,vki->v", X[:, None] - S[j], SN[j]); D = np.where(far, .09, np.where(side < 0, -d[:, 0], d[:, 0])).reshape([len(q) for q in g])
    inside = far.reshape(D.shape) & False; from scipy.ndimage import label; lab, m = label((D >= .089)); out = lab == lab[0, 0, 0]; D = np.where((D >= .089) & ~out & (lab > 0), -.09, D)      # the hollow within
    D = gaussian_filter(D, blur / step); V, F, _, _ = marching_cubes(np.pad(D, 1, constant_values=.09), ease); V = lo + (V - 1) * step; return V, F if np.einsum('ti,ti->', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) > 0 else F[:, ::-1]
def wristed(A, skin, who):
    """The body with its arms out and no hands: from the wrist on, everything lies no further from the arm's axis than the wrist does, so that no sleeve is cut around a thumb."""
    A = A.copy()
    for s in (0, 1): a, b = ARMS[0][8 + 2 * s] @ flip(SHOULDER, s) + ARMS[1][8 + 2 * s], ARMS[0][9 + 2 * s] @ flip(WRIST, s) + ARMS[1][9 + 2 * s]; d = b - a; l = np.linalg.norm(d); d /= l; q = A - a; t = q @ d / l; m = (A[:, 1] * (1 - 2 * s) > 0) & (t > .55); at = np.arange(.62, .93, .01); near = [m & skin & (abs(t - h) < .015) for h in at]; mid = np.array([q[k].mean(0) if k.sum() > 5 else np.full(3, np.nan) for k in near]); wide = np.array([np.percentile(np.linalg.norm(q[k] - c, axis=1), 90) if k.sum() > 5 else 9. for k, c in zip(near, mid)]); w = int(np.argmin(wide)); far = m & who & (t > at[w] - .06); axis = mid[w] - d * (mid[w] @ d); r = q - np.outer(t * l, d) - axis; n = np.linalg.norm(r, axis=1); R = wide[w] * 1.05; k = np.where(far & (n > R), R / np.maximum(n, 1e-6), 1.); A[far] = (a + np.outer(t * l, d) + axis + r * k[:, None])[far]
    return A
def cut(P, T, keep):
    """Cut along keep(P) = 0, keeping what is above."""
    d = keep(P); d = np.where(abs(d) < 1e-5, 1e-5, d); P = list(P); out, new = [], {}
    def on(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: t = d[a] / (d[a] - d[b]); new[k] = len(P); P.append(P[a] + (P[b] - P[a]) * t)
        return new[k]
    for t in T.tolist():
        s = [d[v] > 0 for v in t]; n = sum(s)
        if n == 3: out.append(t)
        elif n: k = s.index(n == 1); a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]; out += [[a, on(a, b), on(a, c)]] if n == 1 else [[on(a, b), b, c], [on(a, b), c, on(a, c)]]
    T = np.array(out); used, inv = np.unique(T, return_inverse=True); return np.array(P)[used], inv.reshape(-1, 3)
def pieces(P, T):
    """Only the largest of the parts that hang together."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; n = len(P); _, l = connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), np.roll(T, 1, 1).ravel())), (n, n)), directed=False); k = np.bincount(l[T[:, 0]]).argmax(); T = T[l[T[:, 0]] == k]; used, inv = np.unique(T, return_inverse=True); return P[used], inv.reshape(-1, 3)
def edges(T): e = np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1); return np.unique(e, axis=0, return_counts=True)
def rim(T): e, n = edges(T); return np.unique(e[n == 1])
def even(P, T, size, turns=8):
    """Triangles of about one size: short edges go, long ones are halved, points move to the middle of their neighbours."""
    for _ in range(turns):
        for shrink in (True, False):
            e, n = edges(T); l = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1); border = np.zeros(len(P), bool); border[e[n == 1].ravel()] = True
            if shrink:
                to = np.arange(len(P)); busy = np.zeros(len(P), bool); near = {}; [near.setdefault(int(a), set()).add(int(b)) or near.setdefault(int(b), set()).add(int(a)) for a, b in e]; P = P.copy(); inner = {tuple(q) for q in e[n == 1].tolist()}
                for k in np.argsort(l):
                    if l[k] > .72 * size: break
                    a, b = int(e[k, 0]), int(e[k, 1])
                    if busy[a] or busy[b] or border[a] and border[b] and (a, b) not in inner or len(near[a] & near[b]) != (1 if (a, b) in inner else 2): continue
                    if border[b] and not border[a]: a, b = b, a
                    if border[a] == border[b]: P[a] = (P[a] + P[b]) / 2
                    to[b] = a; busy[list(near[a] | near[b])] = True
                T = to[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
            else:
                long = {(int(a), int(b)): 0 for (a, b), q in zip(e, l) if q > 1.38 * size}; P = list(P)
                for a, b in long: long[a, b] = len(P); P.append((P[a] + P[b]) / 2)
                out = []
                for t in T.tolist():
                    m = [long.get((min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3]))) for k in range(3)]; c = sum(x is not None for x in m)
                    if c == 0: out.append(t)
                    elif c == 3: out += [[t[0], m[0], m[2]], [m[0], t[1], m[1]], [m[2], m[1], t[2]], m]
                    else:
                        k = next(k for k in range(3) if m[k] is not None and (c == 1 or m[(k + 1) % 3] is not None)); a, b, q = t[k], t[(k + 1) % 3], t[(k + 2) % 3]; x, y = m[k], m[(k + 1) % 3]
                        out += [[a, x, q], [x, b, q]] if c == 1 else [[a, x, q], [x, b, y], [x, y, q]]
                P, T = np.array(P), np.array(out)
        e, n = edges(T); border = np.zeros(len(P), bool); border[e[n == 1].ravel()] = True; w = np.where(border[e[:, 0]] == border[e[:, 1]], 1., 0.); w = np.where(border[e[:, 0]] & (n != 1), 0, w); S, c = np.zeros_like(P), np.zeros(len(P)); wa = np.where(border[e[:, 0]], w * (n == 1), 1.); wb = np.where(border[e[:, 1]], w * (n == 1), 1.); np.add.at(S, e[:, 0], P[e[:, 1]] * wa[:, None]); np.add.at(S, e[:, 1], P[e[:, 0]] * wb[:, None]); np.add.at(c, e[:, 0], wa); np.add.at(c, e[:, 1], wb); N = normals(P, T); d = S / np.maximum(c, 1e-9)[:, None] - P; d[c == 0] = 0; P = P + .5 * (d - np.where(border[:, None], 0, N * (d * N).sum(1, keepdims=True) * .8))
        used, inv = np.unique(T, return_inverse=True); P, T = P[used], inv.reshape(-1, 3)
    return P, T
@njit(cache=True)
def project(X, inv, A, B, L, soft, lam, dt2, turns):
    for _ in range(turns):
        for k in range(len(A)):
            a, b = A[k], B[k]; w = inv[a] + inv[b]
            if w == 0: continue
            d0, d1, d2 = X[a, 0] - X[b, 0], X[a, 1] - X[b, 1], X[a, 2] - X[b, 2]; l = (d0 * d0 + d1 * d1 + d2 * d2) ** .5
            if l < 1e-9: continue
            c = l - L[k]
            if soft[k] < 0 and c < 0: continue                                     # only holds against stretching
            q = abs(soft[k]) / dt2; g = -(c + q * lam[k]) / (w + q); lam[k] += g; g /= l
            X[a, 0] += inv[a] * g * d0; X[a, 1] += inv[a] * g * d1; X[a, 2] += inv[a] * g * d2; X[b, 0] -= inv[b] * g * d0; X[b, 1] -= inv[b] * g * d1; X[b, 2] -= inv[b] * g * d2
def fall(P, T, hold, frames, bodies, gap, stiff, reach, sides, more=.035):
    """Cloth over moving bodies. hold: per point, how fast it follows the place the body gives it (0 not at all, 1 fully); reach: how far from that place it may get; frames: those places; bodies: (points, normals) per frame. sides: (points of an arm, points of a body of an arm): arms only meet sleeves. Returns the points per frame."""
    e, n = edges(T); A, B = e[:, 0], e[:, 1]; L = np.linalg.norm(P[A] - P[B], axis=1) * (1 + more * np.minimum(1 - hold[A], 1 - hold[B])); opp = {}
    for t in T.tolist():
        for k in range(3): opp.setdefault((min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3])), []).append(t[(k + 2) % 3])
    q = np.array([v for v in opp.values() if len(v) == 2]); A, B, L = np.r_[A, q[:, 0]], np.r_[B, q[:, 1]], np.r_[L, np.linalg.norm(P[q[:, 0]] - P[q[:, 1]], axis=1) * (1 + more * .5)]; soft = np.r_[np.full(len(e), 1e-7), np.full(len(q), 6e-4 / stiff)]; o = np.random.default_rng(0).permutation(len(A)); A, B, L, soft = A[o], B[o], L[o], soft[o]
    X = frames[0].copy(); V = np.zeros_like(X); inv = np.where(hold >= 1, 0., 1.); out = []; sub = 12; dt = 1.115 / POSES / sub
    for f in range(1, len(frames)):
        for s in range(sub):
            u = (s + 1) / sub; goal = frames[f - 1] * (1 - u) + frames[f] * u; bp = bodies[f - 1][0] * (1 - u) + bodies[f][0] * u; bn = unit(bodies[f - 1][1] * (1 - u) + bodies[f][1] * u); old = X.copy(); V[:, 2] -= 9.81 * dt; V *= .985; X = X + V * dt; X = X + (goal - X) * hold[:, None] ** 2 * 1.; X[hold >= 1] = goal[hold >= 1]
            d, j = np.empty((len(X), 3)), np.empty((len(X), 3), int)
            for q in (0, 1):
                m, o = np.flatnonzero(sides[0] == q), np.flatnonzero(sides[1] == q)
                if len(m): d[m], k = cKDTree(bp[o]).query(X[m], 3); j[m] = o[k]
            lam = np.zeros(len(A))
            for turn in range(4):
                project(X, inv, A, B, L, soft, lam, dt * dt, 3); t = ((X[:, None] - bp[j]) * bn[j]).sum(-1); w = 1 / (d + 1e-4); m = (w[:, :, None] * bn[j]).sum(1); m = unit(m); depth = (w * t).sum(1) / w.sum(1); push = np.where((depth < gap) & (depth > -.12) & (inv > 0), gap - depth, 0); X = X + m * push[:, None]
            off = X - goal; far = np.linalg.norm(off, axis=1); X = goal + off * np.minimum(1, reach / np.maximum(far, 1e-9))[:, None]; hit = push > 0; V = (X - old) / dt; bv = (bp[j[:, 0]] - (bodies[f - 1][0] * (1 - s / sub) + bodies[f][0] * s / sub)[j[:, 0]]) / dt; rel = V - bv; tn = rel - m * (rel * m).sum(1, keepdims=True); V = np.where(hit[:, None], V - tn * .35, V); sp = np.linalg.norm(V, axis=1, keepdims=True); V *= np.minimum(1, 4 / np.maximum(sp, 1e-9))
        out.append(X.copy())
    return out
# ---------------------------------------------------------------- people
# trousers: ease at hip and hem; skirt: length; top: ease, hem height, share of the arm that is covered, how stiff, how low the collar
# hair: style, length in metres, how far it stands off, colour; shoes: colour of upper and sole
HEADS = [("short", .055, .012, (.045, .028, .018)), ("tail", .20, .008, (.060, .034, .020)), ("short", .070, .015, (.012, .010, .009)), ("long", .30, .012, (.200, .125, .060)), ("short", .040, .010, (.090, .050, .026)), ("bob", .19, .013, (.020, .014, .011)), ("short", .045, .009, (.36, .35, .33)), ("bob", .13, .014, (.30, .29, .27))]
SHOES = [((.030, .030, .034), (.45, .43, .40)), ((.40, .39, .37), (.50, .49, .47)), ((.055, .030, .018), (.030, .025, .020)), ((.035, .028, .030), (.10, .09, .08)), ((.14, .16, .20), (.48, .47, .45)), ((.020, .020, .022), (.42, .41, .40)), ((.040, .024, .016), (.022, .019, .016)), ((.050, .022, .022), (.05, .04, .04))]
CAST = [dict(legs=(.013, .024), top=(.020, .84, 93, 2.0, .012)), dict(legs=(.010, .012), top=(.022, .82, 93, 1.4, .010)), dict(legs=(.014, .022), top=(.020, .80, .52, .8, .0)), dict(skirt=.44, top=(.012, .90, .52, .8, -.012)),
        dict(legs=(.016, .030), top=(.022, .81, .52, .8, .0)), dict(legs=(.010, .016), top=(.018, .83, 93, 1.0, .012)), dict(legs=(.015, .026), top=(.026, .66, 93, 3.0, .016)), dict(skirt=.42, top=(.016, .86, 93, 1.2, .010))]
def person(i):
    c = CAST[i]; groups, k = read(i); body = []
    for part in (SKIN, LEGS, SHIRT): q = [g for g in groups if g[0] == part]; o = np.cumsum([0] + [len(g[2]) for g in q]); P, T = weld(np.concatenate([g[2] for g in q]), np.concatenate([g[4] + a for g, a in zip(q, o)])); body.append((P, T, weights(part, P, T)))
    n = np.cumsum([0] + [len(b[0]) for b in body]); P, W = np.concatenate([b[0] for b in body]), np.concatenate([b[2] for b in body]); T = np.concatenate([b[1] + o for b, o in zip(body, n)]); apart = move(APART, W, P)
    def garment(P0, T0, size, pose, use):
        P0, T0 = even(P0, T0, size); d, j = cKDTree(move(pose, W, P)[use]).query(P0, 6); j = use[j]; w = 1 / (d + .005); G = (W[j] * w[..., None]).sum(1); G /= G.sum(1, keepdims=True); M = np.einsum("vb,bij->vij", G, pose[0]); rest = np.linalg.solve(M, (P0 - G @ pose[1])[..., None])[..., 0]; return P0, T0, G, rest
    ends = [(walk(q / POSES, i), q) for q in range(POSES)]; mix = lambda a, b, n: [a * (1 - smooth(t)) + b * smooth(t) for t in np.arange(1, n) / n]
    def way(Q, G, start, first=None):
        """Places of points in all frames: into the walk, three rounds; and into the standing pose."""
        w = [move(B, G, Q) for B, _ in ends]; s = move(STAND, G, Q); return [start] + mix(start, w[0], 16) + w * 3, [start] + mix(start, s, 16) + [s] * 14
    def simulate(P0, T0, G, rest, hold, extra, gap, stiff, reach, use, pose):
        sides = (G[:, 8:].sum(1) > .5, np.r_[arms[use] > .5, np.zeros(len(extra[0][0][0]) if extra else 0, bool)])
        a, b = way(rest, G, P0); bw, bs = way(P, W, move(pose, W, P)); f = lambda v, e: [(np.concatenate([p[use], q[0]]), np.concatenate([normals(p, T)[use], q[1]])) for p, q in zip(v, e)] if e else [(p[use], normals(p, T)[use]) for p in v]
        r = fall(P0, T0, hold, a, f(bw, extra and extra[0]), gap, stiff, reach, sides); s = fall(P0, T0, hold, b, f(bs, extra and extra[1]), gap, stiff, reach, sides); return r, s
    out = {}; arms = W[:, 8:].sum(1); part = np.repeat([SKIN, LEGS, SHIRT], [len(b[0]) for b in body]); legs_only = np.flatnonzero((arms < .3) & (part != SHIRT)); flare = (part == SHIRT) & (arms < .3) & (P[:, 2] < 1.07); no_hands = np.flatnonzero(~((arms > .5) & (P[:, 2] < .84)) & ~flare)
    if "legs" in c:
        hip, hem = c["legs"]; V, F = shell(apart, T, ((-.32, -.48, .0), (.36, .48, 1.12)), .012, .012); N = normals(V, F); V = V + N * ((hip - .012) + (hem - hip) * over(V[:, 2], .75, .25))[:, None]; V, F = cut(V, F, lambda p: .985 - p[:, 2]); V, F = cut(V, F, lambda p: p[:, 2] - .085); V, F = pieces(V, F); g = garment(V, F, .023, APART, legs_only); hold = over(g[0][:, 2], .925, .955)
    else:
        L = c["skirt"]; n = 80; a = np.arange(n) * 2 * np.pi / n; z = np.linspace(.985, L, int((.985 - L) / .019)); q = P[(P[:, 2] > .78) & (P[:, 2] < 1.0) & (part == LEGS)]; mid = (q.min(0) + q.max(0)) / 2; ray = np.stack([np.cos(a), np.sin(a)]); V = []
        for h in z: rad = ((q[q[:, 2] >= min(h, .97) - .015] - mid)[:, :2] @ ray).max(0) + .008; V.append(np.c_[mid[0] + ray[0] * rad * (1 + .34 * over(h, .84, L)), mid[1] + ray[1] * rad * (1 + .34 * over(h, .84, L)), np.full(n, h)])
        V = np.concatenate(V)
        F = np.array([t for r in range(len(z) - 1) for s in range(n) for t in ([r * n + s, (r + 1) * n + s, r * n + (s + 1) % n], [r * n + (s + 1) % n, (r + 1) * n + s, (r + 1) * n + (s + 1) % n])]); G = np.zeros((len(V), 12)); G[:, 0] = 1; g = (V, F, G, V); hold = over(V[:, 2], .94, .965)
    r, s = simulate(*g, hold, None, .006, 1., np.where(g[0][:, 2] > .8, .03, .055) if 'legs' in c else .02 + .25 * over(g[0][:, 2], .95, .6), legs_only, STAND if 'skirt' in c else APART); out["legs"] = (g, r[-POSES:], s[-1]); first = move(ARMS, g[2], g[3]); under = ([(p, normals(p, g[1])) for p in [first] + r], [(p, normals(p, g[1])) for p in [first] + s])
    ease, hem, arm, stiff, collar = c["top"]; A = move(ARMS, W, P); slim = wristed(A, (part == SKIN) & (arms > .5), arms > .5); keep = ~((arms < .3) & (P[:, 2] < 1.07)); sack = tube([(hem - .1, .98, P[part == LEGS]), (1.08, 1.12, P[(part == SHIRT) & (arms < .3)])], hem - .08, 1.09); V, F = shell(slim, T[keep[T].all(1)], ((-.36, -.80, hem - .05), (.36, .80, 1.60)), ease, .016, more=sack)
    V, F = cut(V, F, lambda p: p[:, 2] - hem); V, F = cut(V, F, lambda p: 1.517 + collar - .42 * (p[:, 0] - .02) - p[:, 2] + np.maximum(abs(p[:, 1]) - .11, 0) * 9)
    cuffs = []
    for s in (0, 1): a, b = ARMS[0][8 + 2 * s] @ flip(SHOULDER, s) + ARMS[1][8 + 2 * s], ARMS[0][9 + 2 * s] @ flip(WRIST, s) + ARMS[1][9 + 2 * s]; d = b - a; l = np.linalg.norm(d); d /= l; q = A[(part == SKIN) & (arms > .5) & (A[:, 1] * (1 - 2 * s) > 0)] - a; t = q @ d / l; at = np.arange(.62, .93, .01); wide = [np.linalg.norm(np.ptp(q[abs(t - h) < .012], 0)) if (abs(t - h) < .012).sum() > 5 else 9. for h in at]; end = arm if arm < .6 else at[int(np.argmin(gaussian_filter(np.array(wide), 1.)))] + .015; V, F = cut(V, F, lambda p: np.where(p[:, 1] * (1 - 2 * s) > .2, l * end - (p - a) @ d, .1)); cuffs.append((a, d, l * end, 1 - 2 * s))
    V, F = pieces(V, F); g = garment(V, F, .023, ARMS, np.flatnonzero(~flare & (part != LEGS) | (part == LEGS) & (P[:, 2] > .85))); low = over(g[0][:, 2], .95, .80)[:, None]; low = low * (g[2][:, 8:].sum(1) < .5)[:, None]; g[2][:] = g[2] * (1 - low); g[2][:, :1] += low; g = (*g[:3], np.linalg.solve(np.einsum('vb,bij->vij', g[2], ARMS[0]), (g[0] - g[2] @ ARMS[1])[..., None])[..., 0]); hold = over(g[0][:, 2], 1.45, 1.475) * (abs(g[0][:, 1]) < .13) * .5; near = sum(over((g[0] - a) @ d, e - .07, e - .01) * (g[0][:, 1] * u > .2) for a, d, e, u in cuffs) * (.012 if arm > .6 else 0); r, s = simulate(*g, hold, under, .007, stiff, .038 - .016 * over(g[2][:, 8:].sum(1), .3, .8) + .10 * over(g[0][:, 2], 1.0, .7) - near, no_hands, ARMS); out["top"] = (g, r[-POSES:], s[-1]); print(i, 'cuff at', round(end, 2)); return i, k, groups, body, out

def shoe(side, size):
    """A low shoe around the ankle joint: [(kind, P, T)], kind 0 upper with laces under it, 1 sole."""
    x = np.array([-.100, -.094, -.080, -.055, -.025, .005, .035, .065, .095, .125, .150, .170, .183, .190]); w = np.array([.012, .025, .033, .036, .036, .037, .041, .046, .049, .047, .041, .031, .018, .005]); h = np.array([.055, .074, .083, .080, .076, .078, .070, .056, .046, .040, .036, .031, .024, .012]); lift = np.array([.004, .001, 0, 0, 0, 0, 0, 0, 0, 0, .003, .007, .011, .014]); bow = .010 * np.sin(np.clip((x + .02) / .2, 0, 1) * np.pi)
    a = np.linspace(0, np.pi, 13); c, d = np.sign(np.cos(a)) * abs(np.cos(a)) ** .75, np.sin(a) ** .75; out = []
    P = np.array([[X, B + W * q, .020 + L + H * v] for X, W, H, L, B in zip(x, w, h, lift, bow) for q, v in zip(c, d)]); n = 13; T = [t for i in range(len(x) - 1) for k in range(n - 1) for t in ([i * n + k, (i + 1) * n + k, (i + 1) * n + k + 1], [i * n + k, (i + 1) * n + k + 1, i * n + k + 1])]; P = np.concatenate([P, P[:n].mean(0)[None], P[-n:].mean(0)[None]]); e = (len(x) - 1) * n; T += [[k, k + 1, len(P) - 2] for k in range(n - 1)] + [[e + k + 1, e + k, len(P) - 1] for k in range(n - 1)] + [[n - 1, 0, len(P) - 2], [e, e + n - 1, len(P) - 1]]; out.append([0, P, np.array(T)])
    m = 28; edge = np.r_[np.c_[x, bow + w + .004], np.c_[x[::-1], (bow - w - .004)[::-1]]]; L = np.r_[lift, lift[::-1]]; k = len(edge); P = np.concatenate([np.c_[edge, L], np.c_[edge * [1.012, 1.02], L + .012], np.c_[edge, L + .025], [[.04, 0, .0]]]); T = [t for r in range(2) for i in range(k) for t in ([r * k + i, r * k + (i + 1) % k, (r + 1) * k + i], [r * k + (i + 1) % k, (r + 1) * k + (i + 1) % k, (r + 1) * k + i])] + [[i, 3 * k, (i + 1) % k] for i in range(k)]; out.append([1, P, np.array(T)])
    for i, X in enumerate((.030, .047, .064, .081)):
        H, W = np.interp(X, x, h) + .0205, np.interp(X, x, w) * .55; b = np.interp(X, x, bow); t = np.linspace(-1, 1, 5); q = np.stack([np.c_[np.full(5, X + o), b + W * t, H - .014 * abs(t) ** 2.2 + z] for o, z in ((-.004, -.001), (0, .003), (.004, -.002))], 0).reshape(-1, 3); out.append([1, q, np.array([v for r in range(2) for k in range(4) for v in ([r * 5 + k, (r + 1) * 5 + k, r * 5 + k + 1], [r * 5 + k + 1, (r + 1) * 5 + k, (r + 1) * 5 + k + 1])])])
    turn = yaw(.09 if side == 0 else -.09); res = []
    for kind, P, T in out:
        P = P * [size, size, 1]; P = P * [1, -1, 1] if side else P; P = P @ turn.T + [-.05 + (BEHIND["ankle"][0] if side else 0), .124 * (1 - 2 * side), 0]; q = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); mid = P.mean(0) - [0, 0, .0]; T = T if ((P[T].mean(1) - mid) * q).sum() > 0 else T[:, ::-1]; res.append((kind, P, T))
    return res
def line(az):
    """How low the hair grows, for a direction from the face (0) to the nape (pi)."""
    return np.interp(abs(az), [0, .5, .9, 1.25, 1.5, 1.75, 2.1, 2.6, 3.15], [1.690, 1.688, 1.668, 1.625, 1.600, 1.598, 1.580, 1.560, 1.550])
def hair(i, SP, ST, cloth, eye):
    """Locks on the head of the standing pose. Returns the scalp under them and the locks, longest first: (P, T), [(points along, normals along, half width)]."""
    style, length, off, _ = HEADS[i]; r = np.random.default_rng(300 + i); N = normals(SP, ST); mid = np.array([.03, 0, 1.64]); az = np.arctan2(SP[:, 1], SP[:, 0] - mid[0]); up = SP[:, 2] - eye - (line(az) - 1.615) * (SP[:, 2].max() - eye) / .118 + (.012 if style == "tail" else 0.); ear = (abs(abs(az) - 1.62) < .24) & (SP[:, 2] < eye + .020); t = ST[((up[ST] > -.004) & ~ear[ST]).all(1)]
    used, inv = np.unique(t, return_inverse=True); base = (SP[used] + N[used] * .0035 * np.clip(up[used] / .02, .15, 1)[:, None], inv.reshape(-1, 3)); a, b, c = SP[t[:, 0]], SP[t[:, 1]], SP[t[:, 2]]; area = np.linalg.norm(np.cross(b - a, c - a), axis=1); n = {"short": 620, "tail": 420, "long": 460, "bob": 460}[style]; k = r.choice(len(t), n, p=area / area.sum()); u = r.random((n, 2)); u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u); root = a[k] + (b - a)[k] * u[:, :1] + (c - a)[k] * u[:, 1:]; rn = unit(N[t[k]].mean(1))
    solid = np.concatenate([SP[SP[:, 2] > 1.35], cloth[0]]); sn = np.concatenate([N[SP[:, 2] > 1.35], cloth[1]]); tree = cKDTree(solid); crown = np.array([-.045, .012, 1.73]); part = .035 if style != "tail" else 0.; away = root - crown; d = np.zeros_like(root); front = over(root[:, 0], .02, .09)
    if style == "short": d = away * [1.0, .9, .6] + np.c_[.12 * front, .10 * front * np.sign(root[:, 1] - part), .03 * front]; L = length * (.75 + .5 * r.random(n)) * (.55 + .45 * over(root[:, 2], 1.60, 1.70))
    elif style == "tail": d = np.array([-.115, 0, 1.655]) - root; L = np.linalg.norm(d, axis=1) * .98
    else: s = np.where(root[:, 1] > part, 1., -1.); d = np.c_[-.5 * np.ones(n) * (root[:, 0] > -.02) - .1, s * .8, -.35 * np.ones(n)] * np.where(root[:, 2:] > 1.66, 1, .3) + [0, 0, -.25]; L = np.clip(root[:, 2] - (1.735 - length) - .02 * r.random(n), .04, None) * 1.12
    seg = 3 if style == "short" else 4 if style == "tail" else 6; d = unit(d + r.normal(0, .16, d.shape) * np.linalg.norm(d, axis=1, keepdims=True)); d = unit(d - rn * (d * rn).sum(1, keepdims=True)); p = root + rn * .002; layer = off * (.35 + .65 * r.random(n)); way, nn = [p.copy()], [rn.copy()]; nrm = rn
    for q in range(1, seg + 1):
        fall_ = {"short": .25, "tail": 0., "long": .9, "bob": .8}[style] * q / seg; d = unit(d + np.array([0, 0, -1.]) * fall_); p = p + d * (L / seg)[:, None]; e, j = tree.query(p, 4); w = 1 / (e + .002); m = unit((sn[j] * w[..., None]).sum(1)); h = (((p[:, None] - solid[j]) * sn[j]).sum(-1) * w).sum(1) / w.sum(1); want = layer * min(1., q / 1.5) + .003; push = np.where(style == "tail", want - h, np.maximum(want - h, 0) if style in ("long", "bob") and q > 2 else want - h); near = e[:, 0] < .06; p = p + m * np.where(near, push, 0)[:, None]; d = np.where(near[:, None], unit(p - way[-1]), d); nrm = unit(np.where(near[:, None], nrm * .5 + m * .5, nrm)); way.append(p.copy()); nn.append(nrm.copy())
    way, nn = np.stack(way, 1), np.stack(nn, 1); wide = {"short": .0065, "tail": .0080, "long": .0095, "bob": .0095}[style] * (.7 + .6 * r.random(n)); locks = [(way[k], nn[k], wide[k]) for k in range(n)]
    if style == "tail":
        t = np.linspace(0, 1, 7)
        for k in range(60): a, rr = r.uniform(0, 6.28), np.sqrt(r.random()); o = np.array([0, np.cos(a), np.sin(a)]) * rr; body = np.array([-.118, 0, 1.655]) + np.c_[-.055 * np.sin(np.pi * np.minimum(t * 1.1, 1)) - .012, 0 * t, -.195 * t ** 1.25]; fat = (.012 + .016 * np.sin(np.pi * t ** .7))[:, None]; m = unit(np.c_[np.full(7, o[2] * .8 - .3), np.full(7, o[1]), np.full(7, .15)]); locks.append((body + np.c_[-o[2] * fat, o[1] * fat, 0 * t], m, .009))
        for k in range(10): a = k * .628; ring = np.array([[-.114 - .004 * j, .014 * np.cos(a + j * .3), 1.655 + .014 * np.sin(a + j * .3)] for j in range(6)]); locks.append((ring, unit(ring - [-.12, 0, 1.655]), .009))
    return base, locks
def strips(locks, wider=1., every=1):
    """Locks as ridged strips: P, N, UV, T."""
    V, N, U, T = [], [], [], []; b = 0
    for way, nn, w in locks:
        k = np.r_[np.arange(0, len(way) - 1, every), len(way) - 1]; way, nn = way[k], nn[k]; m = len(way); d = unit(np.gradient(way, axis=0)); s = unit(np.cross(nn, d)); t = np.linspace(0, 1, m); wd = (w * wider * np.minimum(1, .75 + t) * np.sqrt(np.clip(1.02 - t ** 3, 0, 1)))[:, None]
        V.append(np.stack([way - s * wd - nn * wd * .35, way + nn * wd * .12, way + s * wd - nn * wd * .35], 1).reshape(-1, 3)); N.append(unit(np.stack([nn - s * .75, nn, nn + s * .75], 1)).reshape(-1, 3)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))] / .10; o = (len(V) * .37) % 1; U.append(np.stack([np.c_[np.full(m, o + g), l] for g in (0, .12, .24)], 1).reshape(-1, 2)); q = np.arange(m - 1)[:, None] * 3 + b; T.append(np.concatenate([q + [0, 1, 4], q + [0, 4, 3], q + [1, 2, 5], q + [1, 5, 4]])); b += 3 * m
    P, N, U, T = map(np.concatenate, (V, N, U, T)); f = (np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]) * N[T].mean(1)).sum(1) < 0; T[f] = T[f][:, ::-1]; return P, N, U, T

def rods(lines, r=.0017, sides=6):
    """Round wire along lines of points: P, T."""
    V, F, b = [], [], 0; a = np.arange(sides) * 2 * np.pi / sides
    for q in lines:
        q = np.asarray(q, float); d = unit(np.gradient(q, axis=0)); s = unit(np.cross(d, [0, .3, 1.])); u = np.cross(s, d); V.append((q[:, None] + r * (s[:, None] * np.cos(a)[None, :, None] + u[:, None] * np.sin(a)[None, :, None])).reshape(-1, 3)); n = len(q); k = np.arange(sides); F += [t for i in range(n - 1) for t in np.concatenate([np.c_[i * sides + k, (i + 1) * sides + k, i * sides + (k + 1) % sides], np.c_[i * sides + (k + 1) % sides, (i + 1) * sides + k, (i + 1) * sides + (k + 1) % sides]]) + b]; b += n * sides
    return np.concatenate(V), np.array(F)
def face(i, groups, SP):
    """Where things on the face go: eyes (height, distance from the middle), and the front of the face at a place."""
    E = np.concatenate([g[2] for g in groups if g[0] == EYES]); E = E[E[:, 2] > 1.5]; ez, mid = (E[:, 2].min() + E[:, 2].max()) / 2, (E[:, 1].min() + E[:, 1].max()) / 2; F = SP[(SP[:, 0] > .05) & (SP[:, 2] > 1.5)]; t = cKDTree(F[:, 1:])
    def front(y, z): e, j = t.query(np.c_[y, z], 12); return np.sort(F[j, 0], 1)[:, -4:].mean(1)
    return ez, mid, front
def brows(i, groups, SP):
    ez, mid, front = face(i, groups, SP); r = np.random.default_rng(70 + i); out = []
    for sd in (-1, 1):
        for k in range(34):
            t = r.random(); y = mid + sd * (.013 + .040 * t); z = ez + .0195 + .006 * np.sin(np.pi * min(t * 1.15, 1)) + r.normal(0, .0016) - .003 * t; q = np.linspace(0, 1, 4)[:, None] * [0, sd * .011, .0025 - .006 * t] + [0, y, z]; q[:, 0] = front(q[:, 1], q[:, 2]) + .0016 + .0008 * np.sin(np.linspace(0, np.pi, 4)); out.append((q, unit(np.c_[np.full(4, 1.), np.full(4, sd * .35), np.full(4, .15)]), .0011))
    return out
def glasses(i, groups, SP):
    ez, mid, front = face(i, groups, SP); x = front(np.array([mid]), np.array([ez]))[0] - .006; a = np.linspace(0, 2 * np.pi, 25); pw = lambda v: np.sign(v) * abs(v) ** .55; L = []
    for sd in (-1, 1): L += [np.c_[x - .010 * abs(pw(np.cos(a)) * .0245 + .0335) / .05, mid + sd * (.0335 + .0245 * pw(np.cos(a))), ez - .002 + .0175 * pw(np.sin(a))], [[x - .012, mid + sd * .058, ez + .008], [x - .02, mid + sd * .069, ez + .008], [x - .05, mid + sd * .074, ez + .008], [.045, mid + sd * .077, ez + .010], [.02, mid + sd * .077, ez + .002]]]
    return rods(L + [np.c_[x + .004 * np.sin(np.linspace(0, np.pi, 5)) - .002, mid + np.linspace(-.010, .010, 5), np.full(5, ez + .004) + .003 * np.sin(np.linspace(0, np.pi, 5))]])
# ---------------------------------------------------------------- fewer triangles, the same ones in every pose
@njit(cache=True)
def pick(order, e, cost, limit, near_at, near, tri_at, tri, T, P, mark, border, maxn):
    """Which edges of a sorted list go: no two next to each other, and no triangle may turn over in any pose. Fills mark with where a vertex goes."""
    n = 0; busy = np.zeros(len(mark), np.bool_)
    for k in order:
        if cost[k] > limit or n >= maxn: break
        a, b = e[k, 0], e[k, 1]
        if busy[a] or busy[b]: continue
        common = 0
        for x in range(near_at[a], near_at[a + 1]):
            for y in range(near_at[b], near_at[b + 1]):
                if near[x] == near[y]: common += 1
        if common > (1 if border[a] and border[b] else 2): continue
        ok = True
        for x in range(tri_at[a], tri_at[a + 1]):
            t = T[tri[x]]
            if t[0] == b or t[1] == b or t[2] == b: continue
            for f in range(P.shape[0]):
                o = np.empty((3, 3)); w = np.empty((3, 3))
                for c in range(3):
                    for q in range(3): o[c, q] = P[f, t[c], q]; w[c, q] = P[f, b if t[c] == a else t[c], q]
                u, v = np.cross(o[1] - o[0], o[2] - o[0]), np.cross(w[1] - w[0], w[2] - w[0])
                if (u * v).sum() < .3 * ((u * u).sum() * (v * v).sum()) ** .5 or (v * v).sum() < 1e-16: ok = False; break
            if not ok: break
        if not ok: continue
        mark[a] = b; n += 1; busy[a] = True; busy[b] = True
        for x in range(near_at[a], near_at[a + 1]): busy[near[x]] = True
        for x in range(near_at[b], near_at[b + 1]): busy[near[x]] = True
    return n
def fewer(P, T, counts):
    """P: (poses, points, 3). For each number of triangles in `counts` (falling): (triangles, how far they are from the first ones)."""
    P = np.ascontiguousarray(P, np.float64); T = T.copy(); n = P.shape[1]; Q = np.zeros((len(P), n, 10)); tri3 = P[:, T]; m = np.cross(tri3[:, :, 1] - tri3[:, :, 0], tri3[:, :, 2] - tri3[:, :, 0]); area = np.linalg.norm(m, axis=-1, keepdims=True); m = m / np.maximum(area, 1e-12); d = -(m * tri3[:, :, 0]).sum(-1, keepdims=True); iu = np.triu_indices(4)
    def plane(m, d, w, who): h = np.concatenate([m, d], -1); q = h[..., iu[0]] * h[..., iu[1]] * w; [np.add.at(Q[f], who, q[f]) for f in range(len(P))]
    for c in range(3): plane(m, d, area, T[:, c])
    A = np.zeros((len(P), n, 1)); [np.add.at(A[f], T[:, c], area[f]) for f in range(len(P)) for c in range(3)]; e, k = edges(T); own = {}; [own.setdefault((min(t[a], t[(a + 1) % 3]), max(t[a], t[(a + 1) % 3])), i) for i, t in enumerate(T.tolist()) for a in range(3)]
    for a, b in e[k == 1].tolist(): i = own[a, b]; s = P[:, b] - P[:, a]; g = np.cross(s, m[:, i]); l = np.linalg.norm(g, axis=1, keepdims=True); g = g / np.maximum(l, 1e-12); w = (l ** 2 * 2)[:, None, :]; [plane(g[:, None], -(g * P[:, a]).sum(1)[:, None, None], w, np.array([v])) for v in (a, b)]
    mult = np.where(iu[0] == iu[1], 1., 2.); out = []; worst = 0.; allow = 1e-8
    for goal in counts:
        for turn in range(200):
            if len(T) <= goal: break
            e, k = edges(T); border = np.zeros(n, bool); border[e[k == 1].ravel()] = True; rimmed = np.zeros(len(e), bool); rimmed[k == 1] = True; e = np.r_[e, e[:, ::-1]]; rimmed = np.r_[rimmed, rimmed]; bad = border[e[:, 0]] & ~rimmed; h = np.concatenate([P[:, e[:, 1]], np.ones((len(P), len(e), 1))], -1); cost = ((Q[:, e[:, 0]] * h[..., iu[0]] * h[..., iu[1]] * mult).sum(-1) / A[:, e[:, 0], 0]).max(0); cost = np.maximum(cost, 0) + 1e-9 * ((P[0, e[:, 0]] - P[0, e[:, 1]]) ** 2).sum(1); cost[bad] = 1e9
            order = np.argsort(cost, kind="stable"); s = np.argsort(e[:, 0], kind="stable"); near = e[s, 1]; near_at = np.r_[0, np.cumsum(np.bincount(e[:, 0], minlength=n))]; f = T.ravel(); s = np.argsort(f, kind="stable"); tri = s // 3; tri_at = np.r_[0, np.cumsum(np.bincount(f, minlength=n))]; mark = np.arange(n); limit = max(cost[order[min(len(order) // 6, len(order) - 1)]], 1e-10); got = pick(order, e, cost, limit, near_at, near, tri_at, tri, T, P, mark, border, max((len(T) - goal) // 2, 1))
            if not got:
                if limit >= 1e8: break
                limit = cost[order[len(order) * 2 // 3]]; got = pick(order, e, cost, min(limit, 1e8), near_at, near, tri_at, tri, T, P, mark, border, 50)
                if not got: break
            g = np.flatnonzero(mark != np.arange(n)); Q[:, mark[g]] += Q[:, g]; A[:, mark[g]] += A[:, g]; T = mark[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
        u = np.unique(T); h = np.concatenate([P[:, u], np.ones((len(P), len(u), 1))], -1); q = np.maximum((Q[:, u] * h[..., iu[0]] * h[..., iu[1]] * mult).sum(-1) / A[:, u, 0], 0) ** .5; worst = max(worst, float(np.quantile(q, .9)) * 2); out.append((T.copy(), worst))
    return out
# ---------------------------------------------------------------- a whole person in 17 poses
def flat(rest, T, sleeve):
    """Places on the cloth in metres, for every corner of every triangle; what belongs to a sleeve gets 64 added to the first number, which src/figures.rs reads."""
    c = rest[T]; u = np.zeros((len(T), 3, 2)); arm = sleeve[T].mean(1) > .5; m = c.mean(1); a = np.arctan2(c[..., 1], c[..., 0] - .02); mid = np.arctan2(m[:, 1], m[:, 0] - .02)[:, None]; a = mid + (a - mid + np.pi) % (2 * np.pi) - np.pi; u[..., 0], u[..., 1] = a * .155, c[..., 2]
    s = np.where(m[:, 1] > 0, 1, -1)[:, None, None]; q = c * np.concatenate([np.ones_like(s), s, np.ones_like(s)], -1); up = q[..., 2] > ELBOW[2]; A, B = np.where(up[..., None], ELBOW, WRIST), np.where(up[..., None], SHOULDER, ELBOW); d = unit(B - A); t = ((q - A) * d).sum(-1); f = q - A - d * t[..., None]; a = np.arctan2(f[..., 1], f[..., 0]); mid = a[:, :1]; a = mid + (a - mid + np.pi) % (2 * np.pi) - np.pi; v = np.stack([a * .055, np.where(up, 0, -np.linalg.norm(ELBOW - WRIST)) + t], -1); u[arm] = v[arm]; return u, arm
def turned(P, N, T, deep=.012, thick=.0035):
    """Hems turned in: more points for every pose, and their triangles."""
    e, k = edges(T); own = {}; near = {}
    for t in T.tolist():
        for a in range(3): own[t[a], t[(a + 1) % 3]] = 1; near.setdefault(t[a], set()).update(t)
    rim_ = [(a, b) if (a, b) in own else (b, a) for a, b in e[k == 1].tolist()]; who = sorted({v for q in rim_ for v in q}); at = {v: i for i, v in enumerate(who)}; R = set(who); w = np.array(who); inn = np.stack([P[:, [x for x in near[v] if x not in R] or [v]].mean(1) for v in who], 1); d = unit(inn - P[:, w] + 1e-9); n, o = P.shape[1], len(w); A = P[:, w] - N[:, w] * thick; B = A + d * deep; out = np.concatenate([P, A, B], 1); T2 = [t for a, b in rim_ for i, j in [(at[a], at[b])] for t in ([a, n + i, b], [b, n + i, n + j], [n + i, n + o + i, n + j], [n + j, n + o + i, n + o + j])]; return out, np.array(T2), np.r_[np.arange(n), w, w]
SHARE = (1., .40, .20, .055, .019)
def build(i):
    """Everything about a person: per level a list of (material, points per pose, normals per pose, uv, triangles), and how far each level is off."""
    i, k, groups, body, out = person(i); B = [walk(q / POSES, i) for q in range(POSES)] + [STAND]; made = [[] for _ in SHARE]; err = np.zeros(len(SHARE)); some = [0, 4, 8, 12, 16]
    def put(mat, P, T, uv=None, share=SHARE, late=None):
        """P: (17, points, 3)."""
        N = np.stack([normals(p, T) for p in P]) if late is None else late; lv = fewer(P[some], T, [max(int(len(T) * f), 24) for f in share[1:]]) if len(T) > 60 else [(T, 0.)] * (len(share) - 1)
        for l, (t, e) in enumerate([(T, 0.)] + lv):
            err[l] = max(err[l], e)
            if uv is None: made[l].append((mat, P, N, np.zeros((P.shape[1], 2)), t)); continue
            u, _ = uv(t); key = np.c_[t.ravel(), np.round(u.reshape(-1, 2) * 1e4).astype(np.int64)]; _, a, b = np.unique(key, axis=0, return_index=True, return_inverse=True); v = t.ravel()[a]; made[l].append((mat, P[:, v], N[:, v], u.reshape(-1, 2)[a], b.reshape(-1, 3)))
    def carry(part, p, T=None, W=None): W = weights(part, p, T) if W is None else W; return np.stack([move(b, W, p) for b in B])
    SP, ST, SW = body[0]; put("skin", carry(SKIN, SP, W=SW), ST); g, w, s = out["top"]; base, locks = hair(i, SP, ST, (s, normals(s, g[1])), face(i, groups, SP)[0]); brow = brows(i, groups, SP)
    for l, (f, wide, every) in enumerate(((1, 1, 1), (.55, 1.5, 2), (.22, 2.4, 3), (.07, 4., 4), (0, 0, 0))):
        put_ = lambda P, N, U, T: made[l].append(("hair", carry(HAIR, P), np.stack([unit(N @ b[0][1].T) for b in B]), U, T)); bp = base[0]; keep = fewer(bp[None], base[1], [int(len(base[1]) * SHARE[l])])[0][0] if l else base[1]; put_(bp + normals(*base) * (.006 if l > 2 else 0), normals(*base), np.c_[bp[:, 1], bp[:, 2]] * 10, keep)
        if f: put_(*strips(locks[::1] if f == 1 else [locks[j] for j in np.linspace(0, len(locks) - 1, int(len(locks) * f)).astype(int)], wide, every))
        if l < 3: put_(*strips(brow[:: l * 2 + 1], 1 + l * 1.2, 1))
    for name, mat in (("legs", "legs"), ("top", "shirt")):
        g, w, s = out[name]; P = np.stack(w + [s]); N = np.stack([normals(p, g[1]) for p in P]); arm = np.where(g[2][:, 8:].sum(1) > .5, 1., 0.); lean_ = fewer(P[some], g[1], [int(len(g[1]) * .72)])[0][0]; use, inv = np.unique(lean_, return_inverse=True); P, N, lean_, arm, back = P[:, use], N[:, use], inv.reshape(-1, 3), arm[use], g[3][use]; P2, T2, src = turned(P, N, lean_); rest = back[src]; sl = arm[src]; put(mat, P2, np.concatenate([lean_, T2]), lambda t, rest=rest, sl=sl: flat_uv(rest, t, sl))
    E = np.concatenate([x[2] for x in groups if x[0] == EYES]); E = E[E[:, 2] > 1.5]; cut_ = (E[:, 1].min() + E[:, 1].max()) / 2; a = np.arange(20) * 2 * np.pi / 20                      # eyeballs: white, iris, pupil
    for e in (E[E[:, 1] > cut_], E[E[:, 1] <= cut_]):
        c, R = (e.min(0) + e.max(0)) / 2, np.ptp(e, 0).max() / 2 * .985
        for mat, rings in (("eyes", (.385, .6, .9, 1.25, 1.7)), ("iris", (.165, .27, .385)), ("pupil", (.001, .165))): P = np.array([c + R * np.array([np.cos(t), np.sin(t) * np.cos(u), np.sin(t) * np.sin(u)]) for t in rings for u in a]); n = len(a); T = np.array([t for q in range(len(rings) - 1) for k in range(n) for t in ([q * n + k, (q + 1) * n + k, (q + 1) * n + (k + 1) % n], [q * n + k, (q + 1) * n + (k + 1) % n, q * n + (k + 1) % n])]); put(mat, carry(EYES, P), T, share=(1, .4, .2, .1, .1), late=np.stack([unit(P - c) @ b[0][1].T for b in B]))
    size = .94 if i in (1, 3, 5, 7) else 1.03
    for sd in (0, 1):
        for kind, P, T in shoe(sd, size): W = np.zeros((len(P), 12)); W[:, 4 + 3 * sd] = 1; put(("shoe", "sole")[kind], carry(REST, P, W=W), T, share=(1, .5, .2, .08, .05))
        a = np.arange(14) * 2 * np.pi / 14; z = np.linspace(.06, .19 if 'skirt' in CAST[i] else .115, 6); c = flip(ANKLE, sd) + sd * BEHIND["ankle"]; P = np.array([[c[0] + .004 + np.cos(t) * (.034 + .012 * max(h - .10, 0) / .09), c[1] + np.sin(t) * (.029 + .013 * max(h - .10, 0) / .09), h] for h in z for t in a]); T = np.array([t for r in range(5) for n in range(14) for t in ([r * 14 + n, r * 14 + (n + 1) % 14, (r + 1) * 14 + n], [r * 14 + (n + 1) % 14, (r + 1) * 14 + (n + 1) % 14, (r + 1) * 14 + n])]); W = weights(REST, P); W[:, [2, 3, 4, 5, 6, 7]] = 0; low = 1 - over(P[:, 2], ANKLE[2] - .02, ANKLE[2] + .04); W[:] = 0; W[:, 3 + 3 * sd], W[:, 4 + 3 * sd] = 1 - low, low; put("sock", carry(REST, P, W=W), T, share=(1, .4, .2, .1, .1))
    if i in (0, 4, 6, 7): P, T = glasses(i, groups, SP); put("frame", carry(EYES, P), T, share=(1, .3, .1, .03, .03))
    err[1:] = np.maximum(np.maximum.accumulate(err)[1:], [.003, .008, .02, .05]); print(i, "triangles", [sum(len(x[4]) for x in l) for l in made], "off by", err.round(4).tolist(), flush=True); return i, k, made, err.tolist()
def flat_uv(rest, T, sleeve): u, arm = flat(rest, T, sleeve); u = u / .25; u[arm, :, 0] += 64; return u, arm
def people(): 
    with Pool(8) as pool: return sorted(pool.imap_unordered(build, range(8)), key=lambda x: x[0])
FABRIC = [("045", "030"), ("066", "030"), ("081C", "082A"), ("081C", "066"), ("082A", "030"), ("045", "030"), ("061", "082A"), ("066", "030")]      # of top and trousers or skirt: ambientCG, CC0
def cloth(D, src, n):
    """Colour (only light and dark: the shader dyes it) and normals of a fabric, 25 cm wide."""
    import cv2; from detail import encode, srgb2lin, lin2srgb
    f = lambda k: cv2.resize(cv2.imread(f"{src}/acg/Fabric{n}/Fabric{n}_1K-JPG_{k}.jpg")[..., ::-1], (512, 512), interpolation=cv2.INTER_AREA); c = srgb2lin(f("Color") / 255.) @ [.3, .6, .1]; c = np.clip(lin2srgb(np.clip(.25 * (c / c.mean()) ** .8, 0, 1)) * 255, 0, 255); nn = f("NormalGL"); one = np.full((512, 512, 1), 255.)
    return D.texture(np.uint8(np.dstack([c, c, c, one])), "color"), D.texture(np.uint8(np.dstack([nn, one])), "normal")
def strands(D):
    """Normals and shade of fine hair, running along v."""
    r = np.random.default_rng(5); y, x = np.mgrid[0:256, 0:256] / 256.; h = np.zeros((256, 256))
    for k in range(60): f = r.integers(6, 60); h += np.sin(2 * np.pi * (f * x + r.integers(-1, 2) * y + r.random()) + 1.2 * np.sin(2 * np.pi * (y * r.integers(1, 3) + r.random()))) / f ** .45
    h = (h - h.min()) / np.ptp(h); g = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 3.2; n = unit(np.dstack([-g, g * 0, np.ones_like(g)])); one = np.ones_like(h); return D.texture(np.uint8(np.dstack([n * 127.5 + 127.5, one * 255])), "normal"), D.texture(np.uint8(np.dstack([.45 + .55 * h, .8 + .2 * h, one * 0, one]) * 255), "data")
def add(D, src, made):
    """Puts people from `people()` into a detail pack. src: where ambientCG's fabrics are."""
    from detail import NOTEX, TWO_SIDED
    fab = {n: cloth(D, src, n) for n in dict.fromkeys(x for q in FABRIC for x in q)}; sn, sa = strands(D); plain = lambda c, rough, flags=TWO_SIDED, **k: D.material(12, flags, tint=c, rough=rough, metal=0., **k)
    for i, k, levels, err in made:
        g = read(i)[0]; tint = lambda part: next(q for q in g if q[0] == part)[1]; a, b = FABRIC[i]; upper, sole = SHOES[i]
        M = dict(skin=plain(tint(SKIN)[:3], .5, 0), hair=plain(HEADS[i][3], .52, nscale=.9, tex=(NOTEX, sn, sa)), legs=plain((.3, .3, .3), .88, tex=(*fab[b], NOTEX)), shirt=plain((.9, .9, .9), .92, tex=(*fab[a], NOTEX)), eyes=plain((.52, .49, .47), .30, 0), shoe=plain(upper, .45), sole=plain(sole, .7), iris=plain([(.10, .055, .025), (.05, .03, .018), (.06, .10, .15), (.07, .10, .05)][i % 4 if HEADS[i][3][0] > .03 else 1], .22, 0), pupil=plain((.004, .004, .004), .18, 0), sock=plain((.05, .05, .055) if i % 2 == 0 else (.42, .41, .40), .9), frame=plain((.02, .02, .022), .3))
        order = list(M); D.poses([f"{'half' if q % 2 else 'ped'}_{i}_{q // 2}" for q in range(POSES)] + [f"ped_{i}_{POSES // 2}"], [(e * k, [(M[m], P * k, N, U, T) for m, P, N, U, T in sorted(l, key=lambda x: order.index(x[0]))]) for e, l in zip(err, levels)])
if __name__ == "__main__":
    import pickle, time; t = time.time(); pickle.dump(people(), open(sys.argv[1], "wb")); print("seconds", round(time.time() - t))

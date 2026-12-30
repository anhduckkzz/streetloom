"""The vehicles: python tools/cars.py [OUT]   ->  src/cars.bin, which the engine puts in place of the pack's own car meshes.
Every kind takes its shape from tools/models/<kind>.npz, drawn by tools/car_loft.py; here it gets its normals, its clusters and its materials.
Needs numpy and scipy only. x forward, y left, z up, metres."""
import os, struct, sys
from multiprocessing import Pool, cpu_count
import numpy as np
from scipy.spatial import cKDTree

# Materials: name -> (colour, roughness, metal, flags, emission, lamp). Lamp: which light of the car switches it (see shade.comp).
TINT, GLASS, PAINT, EMIT, NIGHT = 4, 8, 16, 64, 256
MATS = dict(paint=((.75,) * 3, .30, 0., PAINT | TINT, 0., 0), glass=((.010, .012, .014), .04, 0., GLASS, 0., 9), dark=((.016, .016, .018), .55, 0., 0, 0., 0), gloss=((.008, .008, .009), .12, 0., 0, 0., 0), chrome=((.60, .61, .63), .18, .95, 0, 0., 0),
            lens=((.075, .078, .085), .06, .3, GLASS, 0., 0), head=((.42, .435, .45), .08, .3, 0, 18., 1), tail=((.17, .005, .004), .08, 0., 0, 2.6, 2), left=((.30, .093, .007), .12, 0., 0, 7., 3), right=((.30, .093, .007), .12, 0., 0, 7., 4), back=((.55, .55, .57), .10, 0., 0, 3., 5),
            plate=((.62, .62, .58), .5, 0., 0, 0., 10), tyre=((.020, .020, .021), .85, 0., 0, 0., 0), rim=((.42, .43, .45), .28, .9, 0, 0., 0), disc=((.20, .20, .21), .4, .8, 0, 0., 0), white=((.70, .70, .68), .4, 0., 0, 0., 0), fixed=((.75,) * 3, .30, 0., PAINT, 0., 0))

MATS["reflector"] = ((.33,.009,.005),.20,.12,0,0.,0)
MATS["well"] = ((.010,.010,.011),1.,0.,0,0.,0)   # inside the wheel arches
MATS.update(liner=((.022, .022, .024), .75, 0., 0, 0., 0), floor=((.13, .10, .07), .8, 0., 0, 0., 0), carton=((.30, .20, .11), .85, 0., 0, 0., 0), sand=((.33, .24, .14), .95, 0., 0, 0., 0), steel=((.55, .56, .57), .28, .8, 0, 0., 0),
            blue=((.010, .035, .33), .15, 0., 0, 0., 0), red=((.42, .012, .010), .3, 0., 0, 0., 0), amber=((.55, .20, .010), .2, 0., 0, 0., 0), sign=((.80, .42, .05), .4, 0., 0, 0., 0))
MATS["silver"] = ((.34,.34,.35),.38,.6,0,0.,0)

# The kinds the pack already knows come first, in its order. The list the numbers of the simulation come from is KINDS in src/engine.rs and python/streetloom/scenario.py.
ORDER = ["sedan", "coupe", "hatch", "wagon", "suv", "mini", "taxi", "pickup", "van", "minibus", "bus", "truck",
         "crossover", "esuv", "bigsuv", "offroad", "compact", "hothatch", "fastback", "saloon", "classic", "boxy", "mpv", "panel", "kei", "minitruck", "school", "box", "commuter", "supermini", "softroader",
         "executive", "notchback", "police", "esedan", "liftback", "micro", "cityev", "retro", "tallwagon", "estate", "allroad", "smallsuv", "coupesuv", "longsuv", "trail", "familyvan", "cab", "singlecab", "longbed",
         "highroof", "shuttle", "ambulance", "parcel", "coach", "flatbed", "tipper", "garbage", "tanker", "fire"]
COLOUR = dict(taxi=(.74, .43, .02), bus=(.50, .045, .035), truck=(.20, .30, .42), school=(.80, .42, .02), police=(.72, .73, .74), ambulance=(.74, .74, .72), cab=(.018, .018, .020), coach=(.66, .68, .70), tipper=(.62, .30, .03), garbage=(.10, .28, .14), fire=(.50, .012, .010))   # of the parts that have one colour on every vehicle of a kind
CLASS = dict(bus=16, coach=16, school=16, **dict.fromkeys(("truck", "box", "flatbed", "tipper", "garbage", "tanker", "fire"), 15))   # what the labels call it; the rest are cars
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
def oct8(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9); o = n[:, :2].copy(); m = n[:, 2] < 0; o[m] = (1 - np.abs(n[m][:, 1::-1])) * np.where(n[m][:, :2] >= 0, 1, -1); return np.round(np.clip(o, -1, 1) * 127).astype(np.int8)
def oct16(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9); o = n[:, :2].copy(); m = n[:, 2] < 0; o[m] = (1 - np.abs(n[m][:, 1::-1])) * np.where(n[m][:, :2] >= 0, 1, -1); return np.round(np.clip(o, -1, 1) * 32767).astype(np.int16)
def normals(P, F, crease=38.):
    """Welds equal places; a corner's normal is the mean of the faces around it that turn less than `crease` degrees away from its own."""
    _, inv = np.unique(np.round(P, 5), axis=0, return_inverse=True); W = inv.reshape(-1)[F]; T = P[F]; fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); un = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-15); cos = np.cos(np.radians(crease)); c = W.ravel(); face = np.repeat(np.arange(len(F)), 3); order = np.argsort(c, kind="stable"); c2, f2 = c[order], face[order]; start = np.r_[0, np.where(np.diff(c2))[0] + 1, len(c2)]; N = np.zeros((len(c), 3))
    for a, b in zip(start[:-1], start[1:]): fs = f2[a:b]; ok = un[fs] @ un[fs].T > cos; N[order[a:b]] = ok @ fn[fs]
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15; return N.reshape(-1, 3, 3)
def level(z, d):
    """[(material, wheel, P, N, F)] of the body and of its wheel in the four places; normals taken over all materials of a piece together."""
    P, F, m = np.float64(z[f"P{d}"]), z[f"F{d}"], z[f"M{d}"]; mid = (z["P0"].max(0) + z["P0"].min(0)) / 2 * [1, 0, 0]; pieces = [(P - mid, F, m, None)]
    for i, (x, y, r) in enumerate(np.float64(z["hubs"])):
        for sd in (1, -1): c = x - mid[0], y * sd, r; f = z[f"f{d}"]; pieces.append((z[f"p{d}"] * [1, sd, 1] + c, f if sd > 0 else f[:, ::-1], z[f"m{d}"], (c, 2 if i == 0 else 1, r)))
    out = []
    for P, F, mat, w in pieces:
        P = np.round(P, 5); T = P[F]; good = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 1e-9; F, mat = F[good], mat[good]; N = normals(P, F)
        for m in dict.fromkeys(mat.tolist()): k = mat == m; V = np.c_[P[F[k]].reshape(-1, 3), np.round(N[k].reshape(-1, 3), 3)]; U, inv = np.unique(V, axis=0, return_inverse=True); f = inv.reshape(-1, 3); first = np.zeros(len(U), int); first[inv.reshape(-1)] = np.arange(len(V)); out.append((m, w, U[:, :3], N[k].reshape(-1, 3)[first], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]))
    return out
def clusters(P, F):
    """Grows groups of at most 64 vertices and 124 triangles, always taking the neighbour that adds the fewest vertices."""
    at_v = {}; [at_v.setdefault(v, []).append(i) for i, t in enumerate(F.tolist()) for v in t]; T = F.tolist(); C = P[F].mean(1); left = np.ones(len(T), bool); order = np.lexsort((C[:, 2], C[:, 1], np.round(C[:, 0], 1))); at_ = 0; out = []
    while True:
        while at_ < len(order) and not left[order[at_]]: at_ += 1
        if at_ == len(order): return out
        cur, g, edge = {}, [], {int(order[at_])}; mid = C[order[at_]]
        while len(g) < 124:
            best = min(((sum(v not in cur for v in T[i]), float(((C[i] - mid) ** 2).sum()), i) for i in edge), default=None)
            if best is None:
                rest = np.where(left)[0]
                if not len(rest) or not g: break
                d = ((C[rest] - mid) ** 2).sum(1); j = int(d.argmin()); size = np.ptp(P[list(cur)], axis=0).max()
                if d[j] > max(size, .12) ** 2 or len(cur) > 61: break
                edge = {int(rest[j])}; continue
            if len(cur) + best[0] > 64: break
            i = best[2]; edge.discard(i); left[i] = False; g.append([cur.setdefault(v, len(cur)) for v in T[i]]); edge |= {j for v in T[i] for j in at_v[v] if left[j]}
        out.append((np.fromiter(cur, int, len(cur)), np.uint32(g)))
def samples(L, step=.03):
    """Points spread over the surface, to measure how far two levels lie apart."""
    P = np.concatenate([p[F].reshape(-1, 3, 3) for _, _, p, _, F in L]); a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2; n = np.maximum(np.ceil(a / step ** 2 * 2).astype(int), 1); i = np.repeat(np.arange(len(P)), n); r = np.random.default_rng(1).random((len(i), 2)); r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]; return P[i, 0] + (P[i, 1] - P[i, 0]) * r[:, :1] + (P[i, 2] - P[i, 0]) * r[:, 1:]
def work(name):
    """All levels of a car: [(error, [(material, wheel, P, N, clusters)])]."""
    z = np.load(f"{MODELS}/{name}.npz"); L = [level(z, d) for d in range(4)]; full = samples(L[0], .02); err = 0.; out = []
    for d, q in enumerate(L):
        if d: err = max(float(np.quantile(cKDTree(samples(q, .012)).query(full)[0], .98)), err * 1.6, (0, .006, .025, .07)[d])
        out.append((err, [(m, w, P, N, clusters(P, F)) for m, w, P, N, F in q]))
    return out
def write(path, order=ORDER, work=work, seats=None):
    """Header 'LSCR', sizes in bytes, then materials, meshes and meshlets in the layout of the pack, vertices of 12 (the last 4 are the normal once more, finer) and triangles of 3 bytes (see Pack::new_cars)."""
    names, mats, meshes, lets, vb, tb = {}, [], [], [], [], []; nv = nt = 0
    def mat(m, car):
        key = (m, CLASS.get(car, 14), COLOUR[car] if m == "fixed" else None)
        if key not in names: c, rough, metal, fl, emit, lamp = MATS[m]; names[key] = len(mats); mats.append(struct.pack("4f4f4I2IfI", *(key[2] or c), 0., rough, metal, 1., 1., *(0xffffffff,) * 4, key[1], fl | 1024, emit, lamp))
        return names[key]
    with Pool(min(6, cpu_count())) as pool: made = pool.map(work, order, 1)
    for name, L in zip(order, made):
        lo = np.min([p.min(0) for _, q in L for _, _, p, _, _ in q], 0); hi = np.max([p.max(0) for _, q in L for _, _, p, _, _ in q], 0); a, e = lo, hi - lo; table = []; glass = seats or np.load(f"{MODELS}/{name}.npz")["seats"].tolist()   # where the first row's backs stand, how high the seats are, how many rows, half the width inside: see cabin() in shade.comp
        for err, q in L:
            first, tris = len(lets), 0
            for m, w, P, N, groups in q:
                # Reuse non-wheel meshlet metadata for markings in fitted vehicle coordinates.
                # Front and rear plates sit at different heights. Both halves share the same bounds.
                if m == "plate":
                    def plate_bounds(front):
                        points = P[(P[:, 0] > 0) == front]
                        if not len(points):
                            return 0., .11
                        z = points[:, 2]
                        return (z.min() + z.max()) * .5, max(z.max() - z.min(), .01)
                    marking = (*plate_bounds(True), *plate_bounds(False))
                elif m in ("head", "tail", "left", "right", "back"):
                    marking = (P[:, 2].min(), P[:, 2].max(), abs(P[:, 1]).min(), abs(P[:, 1]).max())
                else:
                    marking = glass
                for v, t in groups:
                    p = P[v]; c = (p.min(0) + p.max(0)) / 2; rad = np.linalg.norm(p - c, axis=1).max(); fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); fn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-15); ax, cut, uv = np.float64([0, 0, 1]), 1., marking
                    if w is None: s = fn.sum(0); s /= max(np.linalg.norm(s), 1e-9); k = (fn @ s).min(); ax, cut = (s, np.sqrt(max(1 - k * k, 0))) if k > .1 else (ax, cut)
                    else: c, rad, uv = np.float64(w[0]), np.linalg.norm(p - w[0], axis=1).max(), (*w[0], -float(w[1]))   # turns: its place is the whole wheel, and it faces every way
                    lets.append(struct.pack("4f4f4f4I", *c, rad * 1.0001 + 1e-4, *ax, min(cut + 2e-3, 1.), *uv, nv, nt, len(v) | len(t) << 8, mat(m, name))); o = np.zeros(len(v), np.dtype([("p", "<u2", 3), ("n", "i1", 2), ("fine", "<i2", 2)])); o["fine"] = oct16(N[v]); o["p"] = np.round((p - a) / e * 65535); o["n"] = oct8(N[v]); vb.append(o.tobytes()); tb.append(t.astype(np.uint8).tobytes()); nv += len(v); nt += len(t); tris += len(t)
            table.append((first, len(lets) - first, err, tris))
        meshes.append(struct.pack("32s4f4f4f", ("car_" + name).encode(), *(a + e / 2), np.linalg.norm(e) / 2, *a, float(len(L)), *e, 0.) + b"".join(struct.pack("2IfI", *x) for x in table + [(0, 0, 0., 0)] * 2)); print(f"{name:<8} size {e.round(3).tolist()}  triangles {[x[3] for x in table]}  clusters {[x[1] for x in table]}  error {[round(x[2], 3) for x in table]}", flush=True)
    s = [b"".join(mats), b"".join(meshes), b"".join(lets), b"".join(vb), b"".join(tb)]; open(path, "wb").write(struct.pack("4s5I", b"LSCS", *[len(x) for x in s]) + b"".join(s)); print(sum(map(len, s)) // 1024, "KiB")
if __name__ == "__main__": write(sys.argv[1] if len(sys.argv) > 1 else __file__.replace("\\", "/").rsplit("/", 2)[0] + "/src/cars.bin")

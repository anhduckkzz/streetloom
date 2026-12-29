"""blender -b --factory-startup --python tools/car_levels.py -- RAW OUT name ...   Makes the levels of the meshes of tools/car_models.py, for tools/cars.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils.bvhtree import BVHTree
from car_suv import lighter, seen
def whole(v, f, m):
    """Takes out needles: a corner that lies on the opposite side of its triangle (under .4 mm away) cuts that side for the neighbour too, and the needle goes."""
    for _ in range(8):
        q = v[f]; l = np.linalg.norm(q - np.roll(q, -1, 1), axis=2); k = l.argmax(1); r = np.arange(len(f)); h = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / (l[r, k] + 1e-12); thin = np.where(h < 4e-4)[0]; side = {}
        for i, t in enumerate(f):
            for j in range(3): side.setdefault((t[j], t[(j + 1) % 3]), []).append(i)
        gone, used, new, kind = np.zeros(len(f), bool), set(), [], []
        for i in thin:
            a, b, c = np.roll(f[i], -k[i]); n = side.get((b, a), [])         # a b: the long side, c: the corner on it
            if i in used or len(n) > 1 or (n and n[0] in used): continue
            used.add(i); gone[i] = True
            if n:
                n = n[0]; used.add(n); e = next(x for x in f[n] if x not in (a, b)) if len(set(f[n])) == 3 else None
                gone[n] = True
                if e is not None and e != c: new += [(b, c, e), (c, a, e)]; kind += [m[n]] * 2
        if not gone.any(): break
        f = np.r_[f[~gone], np.array(new, f.dtype).reshape(-1, 3)]; m = np.r_[m[~gone], np.array(kind, m.dtype)]
    return v, f, m
raw, out, names = (a := sys.argv[sys.argv.index("--") + 1:])[0], a[1], a[2:]
for name in names:
    z = np.load(f"{raw}/{name}.npz"); V, F, M = z["V"].astype(float), z["F"], z["M"]; k = seen(V, F) | (M == "well"); F, M = F[k], M[k]; q = {}; skin = BVHTree.FromPolygons(V.tolist(), F.tolist())
    for d in range(4):
        v, f, m = lighter(V, F, M, (36000, 11000, 3000, 900)[d], (0, .03, .12, .30)[d], 1.2 if d == 0 else 0., 3., .002); v, f, m = whole(v, f, m); stray = 0
        for i, x in enumerate(v):                                            # simplifying throws a corner far out now and then: back to the skin
            at, _, _, far = skin.find_nearest(x.tolist())
            if far > (.006, .012, .03, .07)[d]: v[i] = at; stray += 1
        q.update({f"P{d}": np.float32(v), f"F{d}": np.int32(f), f"M{d}": m})
    xf, xr, r, y = z["wheel"]; np.savez_compressed(f"{out}/{name}.npz", hubs=np.float32([(xf, y, r), (xr, y, r)]), **q); print("level", name, len(F), [len(q[f"F{d}"]) for d in range(4)], flush=True)

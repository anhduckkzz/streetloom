"""py -3.11 tools/fronts_pack.py FRONTS.npz [OUT]     Packs what tools/fronts.py modelled into src/fronts.bin (read by Pack::add_fronts)."""
import os, struct, sys
import numpy as np
from detail import Detail
ERR = (0., .014, .045, .13)
def main():
    z = np.load(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "fronts.bin"); D = Detail(); names = [str(m) for m in z["mats"]]; got = {}
    for k in z.files:
        if k != "mats": n, l, m = k.split("|"); got.setdefault(n, {}).setdefault(int(l), []).append((int(m), z[k]))
    for n, lv in got.items():
        lods = []
        for l in sorted(lv):
            q = []
            for m, t in lv[l]:
                N = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); size = np.linalg.norm(N, axis=1); t, N = t[size > 1e-9], (N / np.maximum(size, 1e-12)[:, None])[size > 1e-9]
                c = t.mean(1); o = np.lexsort((c[:, 0], np.floor(c[:, 2] / .75), np.floor(c[:, 0] / .75))); t, N = t[o], N[o]
                key = np.round(np.c_[t.reshape(-1, 3), np.repeat(N, 3, 0)], 3); u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); q.append((m, np.float64(t.reshape(-1, 3)[first]), np.repeat(N, 3, 0)[first], np.zeros((len(u), 2)), inv.reshape(-1, 3)))
            lods.append((ERR[l], q))
        while len(lods) > 1 and sum(len(x[4]) for x in lods[-1][1]) > .85 * sum(len(x[4]) for x in lods[-2][1]): lods.pop()          # a level that saves nothing
        D.mesh(n, lods)
    parts = [b"".join(struct.pack("64s", n.encode()) for n in names), *(b"".join(x) for x in (D.meshes, D.lets, D.verts, D.tris))]
    with open(out, "wb") as f: f.write(struct.pack("<4s5I", b"LSFR", *map(len, parts)) + b"".join(parts))
    print(out, os.path.getsize(out) // 1024, "KiB")
main()

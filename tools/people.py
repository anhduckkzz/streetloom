"""Pedestrians from the MakeHuman base mesh and targets (CC0): body shape, simple clothes, and one walk cycle baked as poses."""
import json, os, numpy as np
FRAMES, CYCLE = 8, 1.45  # poses per cycle, metres walked per cycle
class Human:
    def __init__(s, root):
        s.root, s.V, s.F, g = root, [], {}, None
        for l in open(f"{root}/3dobjs/base.obj"):
            if l.startswith("v "): s.V.append([float(x) for x in l.split()[1:4]])
            elif l.startswith("g "): g = l[2:].strip()
            elif l.startswith("f "):
                q = [int(x.split("/")[0]) - 1 for x in l.split()[1:]]; s.F.setdefault(g, []).extend([(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1)])
        s.V = np.array(s.V); s.F = {k: np.array(v) for k, v in s.F.items()}
        r = json.load(open(f"{root}/rigs/default.mhskel")); s.bones, s.joints = r["bones"], r["joints"]
        order, done = [], set()
        while len(order) < len(s.bones):
            for b, d in s.bones.items():
                if b not in done and (d["parent"] is None or d["parent"] in done): order.append(b); done.add(b)
        s.order = order; w = json.load(open(f"{root}/rigs/default_weights.mhw"))["weights"]; W = np.zeros((len(s.V), len(order)))
        for b, l in w.items():
            l = np.array(l); W[l[:, 0].astype(int), order.index(b)] = l[:, 1]
        t = W.sum(1); W[t < 1e-6, order.index("root")] = 1; s.W = W / W.sum(1, keepdims=True); s.main = np.array(order)[s.W.argmax(1)]
    def target(s, V, path, w):
        for l in open(f"{s.root}/targets/{path}.target"):
            p = l.split()
            if len(p) == 4 and p[0].isdigit(): V[int(p[0])] += w * np.array([float(x) for x in p[1:]])
    def shape(s, race, sex, age, weight, height):
        V = s.V.copy(); s.target(V, f"macrodetails/{race}-{sex}-{age}", 1); s.target(V, f"macrodetails/universal-{sex}-{age}-averagemuscle-{weight}weight", 1)
        if height: s.target(V, f"macrodetails/height/{sex}-{age}-averagemuscle-{weight}weight-{height[0]}height", height[1])
        return V
    def pose(s, V, phase):
        J = {k: V[v].mean(0) for k, v in s.joints.items()}; rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        R, d = {}, np.radians
        for side, off, sg in ((".L", 0., 1), (".R", .5, -1)):
            p = (phase + off) % 1; bump = lambda c, w: np.exp(-(((p - c + .5) % 1 - .5) / w) ** 2); c = np.cos(2 * np.pi * p)
            hip, knee = d(24 * c + 3), d(5 + 14 * bump(.14, .09) + 56 * bump(.72, .12)); R["upperleg01" + side] = rx(-hip); R["lowerleg01" + side] = rx(knee); R["foot" + side] = rx(d(8 * bump(.62, .08) - 6 * bump(.95, .1)) + hip * .25 - knee * .12)
            a, b = J[s.bones["upperarm01" + side]["head"]], J[s.bones["lowerarm01" + side]["head"]]; down = np.arctan2(abs(b[0] - a[0]), a[1] - b[1]) - d(9)
            R["upperarm01" + side] = rx(d(17 * c + 6)) @ rz(-sg * down); R["lowerarm01" + side] = rx(-d(2 + 8 * (1 + c) / 2))
        G = {}
        for b in s.order:
            h = J[s.bones[b]["head"]]; M = np.eye(4); r = R.get(b, np.eye(3)); M[:3, :3] = r; M[:3, 3] = h - r @ h; q = s.bones[b]["parent"]; G[b] = (G[q] if q else np.eye(4)) @ M
        T = np.einsum("vb,bij->vij", s.W, np.stack([G[b] for b in s.order])); return np.einsum("vij,vj->vi", T[:, :3, :3], V) + T[:, :3, 3]
def normals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros_like(P); [np.add.at(N, F[:, k], n) for k in range(3)]; return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
def dress(h, V, female, long_hair, skirt, short_sleeve):
    """Face sets per garment, chosen on the rest pose: (name, faces, inflation in units of 10 cm)."""
    body, m = h.F["body"], h.main[h.F["body"]]; is_ = lambda *p: np.array([[any(x.startswith(q) for q in p) for x in r] for r in m]).all(1)
    hands = is_("wrist", "finger", "metacarpal", "lowerarm02") | (is_("lowerarm", "wrist", "finger", "metacarpal") if short_sleeve else False); feet = is_("foot", "toe"); face = ~is_("spine", "pelvis", "root", "breast", "clavicle", "shoulder", "upper", "lower", "wrist", "finger", "metacarpal", "foot", "toe")
    y, z = V[body][:, :, 1].mean(1), V[body][:, :, 2].mean(1); top = V[body][face][:, :, 1].max(); headh = top - J_neck(h, V); scalp = face & (y > top - headh * .36) & ((z < V[body][face][:, :, 2].max() - 1.05) | (y > top - headh * .13)) | face & (y > top - headh * .62) & (z < V[body][face][:, :, 2].min() + 1.15)
    t = h.F["helper-tights"]; tm = h.main[t]; ty = V[t][:, :, 1].mean(1); waist = V[h.joints["spine04____head"]].mean(0)[1] if "spine04____head" in h.joints else 1.; arm = np.array([[x.startswith(("lowerarm", "wrist")) for x in r] for r in tm]).any(1)
    legs = ty < waist; out = [("skin", body[face | hands | is_("lowerleg", "lowerarm", "wrist")], .0), ("shoes", body[feet], .13), ("hair", body[scalp], .16)]
    out += [("trousers", t[legs & ~arm & (~np.array([[x.startswith(('foot', 'toe')) for x in r] for r in tm]).any(1) if not skirt else (ty > waist - 1.5))], .1), ("shirt", t[~legs & ~(arm if short_sleeve else np.zeros_like(arm))], .14)]
    if skirt: out.append(("trousers", h.F["helper-skirt"][V[h.F["helper-skirt"]][:, :, 1].mean(1) > waist - 5.5], .12))
    if long_hair:
        H = h.F["helper-hair"]; hy, hz = V[H][:, :, 1].mean(1), V[H][:, :, 2].mean(1); out.append(("hair", H[(hz < .55) | (hy > top - headh * .14)], .05))
    return out + [("eyes", np.concatenate([h.F["helper-l-eye"], h.F["helper-r-eye"]]), .0)]
def J_neck(h, V): return V[h.joints["neck01____head"]].mean(0)[1]
# race, sex, age, weight, height, long hair, skirt, short sleeves
CAST = [("caucasian", "male", "young", "average", None, 0, 0, 0), ("asian", "female", "young", "average", None, 1, 0, 0), ("african", "male", "young", "average", ("max", .12), 0, 0, 1), ("caucasian", "female", "young", "average", None, 1, 1, 1),
        ("asian", "male", "young", "min", None, 0, 0, 1), ("african", "female", "young", "average", None, 1, 0, 0), ("caucasian", "male", "old", "max", None, 0, 0, 0), ("asian", "female", "old", "average", None, 0, 1, 0)]
def characters(root):
    """Yields (index, frame, [(part, P, N, UV, F)]) in metres: x forward, y left, z up, feet at 0."""
    h = Human(root)
    for i, (race, sex, age, wt, ht, lh, sk, ss) in enumerate(CAST):
        V = h.shape(race, sex, age, wt, ht); parts = dress(h, V, sex == "female", lh, sk, ss); rest = normals(V, np.concatenate([h.F["body"]])); restt = normals(V, h.F["helper-tights"]); g = {}
        for k in range(FRAMES + 1):  # the last pose is standing
            P = h.pose(V, k / FRAMES) if k < FRAMES else (h.pose(V, .25) * .5 + h.pose(V, .75) * .5); out = []
            for name, F, inf in parts:
                src = h.F["helper-tights"] if name in ("trousers", "shirt") and len(F) and F.min() >= h.F["helper-tights"].min() and F.max() <= h.F["helper-tights"].max() else (F if name in ("hair", "trousers") and F.min() > 13380 else h.F["body"])
                N = normals(P, src); Q = P + N * inf; used, idx = np.unique(F, return_inverse=True); f = idx.reshape(-1, 3); uv = V[used][:, [0, 1]] * .1 * 3; out.append((name, Q[used], N[used], uv, f))
            low = min(o[1][:, 1].min() for o in out); m = lambda a: np.float32(a[:, [2, 0, 1]]); yield i, k, [(n, m((Q - [0, low, 0]) * .1), m(N), np.float32(u), np.uint32(f)) for n, Q, N, u, f in out]

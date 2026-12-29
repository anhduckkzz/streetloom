"""blender -b -Y --factory-startup SUV.blend --python tools/car_suv.py -- tools/models/suv.npz
Turns "Generic SUV ZYX0" by 1DInc (CC0, https://blendswap.com/blend/29795) into the levels that tools/cars.py reads: outer surfaces only, in the materials of cars.py,
the wheels as parts of their own. x forward, y left, z up, metres."""
import sys
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
LENGTH, LEVELS, WHEEL = 4.746, (30000, 9500, 3000, 1000), (3400, 1200, 360, 90)
SKIP = ("SNOW", "DMG", "MAN", "INT_", "ZYX0_020", "ZYX0_006", "ZYX0_007", "ZYX0_011", "1SBD")   # the snow, the wreck, the driver, the inside and the lettering
def wanted(o): return o.type == "MESH" and abs(o.matrix_world.translation.x) < 2.9 and not any(k in o.name for k in SKIP)
def read():
    """All triangles: places, corners, the name of the material of each, and whether it belongs to a wheel."""
    V, F, M, W = [], [], [], []; n = 0
    for o in filter(wanted, bpy.data.objects):
        for m in o.modifiers:
            if m.type == "SUBSURF": m.levels = 0 if "WHEEL" in o.name or "2SBD.001" in o.name else 1
    dg = bpy.context.evaluated_depsgraph_get()
    for o in filter(wanted, bpy.data.objects):
        m = o.evaluated_get(dg).to_mesh(); m.calc_loop_triangles(); v = np.zeros(len(m.vertices) * 3); m.vertices.foreach_get("co", v); w = np.array(o.matrix_world); v = (v.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]) * [-1, -1, 1]
        t = len(m.loop_triangles); f = np.zeros(t * 3, int); m.loop_triangles.foreach_get("vertices", f); k = np.zeros(t, int); m.loop_triangles.foreach_get("material_index", k); f = f.reshape(-1, 3)[:, ::1 if np.linalg.det(w[:3, :3]) > 0 else -1]; names = np.array([s.material.name[6:] for s in o.material_slots])[k]
        c = v[f].mean(1); M.append([material(o.name, a, p) for a, p in zip(names, c)]); V.append(v); F.append(f + n); W.append(np.full(t, "WHEEL" in o.name)); n += len(v)
    V, F, M, W = np.concatenate(V), np.concatenate(F), np.concatenate(M), np.concatenate(W); k = M != ""; return V, F[k], M[k], W[k]
def material(o, m, p):
    side = "left" if p[1] > 0 else "right"; y = abs(p[1])
    if "WHEEL" in o: return "tyre" if m == "TIRES" else "rim"
    if m == "GLASS_RED": return side if p[0] > 0 and p[2] > .7 else "tail" if p[2] > .8 else "reflector"
    if m == "GLASS":
        if "ZYX0_013" in o: return "back" if y < .56 else side if y < .66 else "tail"
        if "ZYX0_027" in o or "ZYX0_033" in o or "2SBD.001" in o: return ""                  # the covers of the front lamps: what lies behind them is what one sees
        return "chrome" if y > .90 else "glass"                           # mirrors
    if m == "PLASTIC_BLACK" and p[2] > 1.66 and p[0] < -1.: return "" if p[2] > 1.69 else "dark"          # the aerial
    return dict(CARPAINT="paint", LIGHT="head", CHROME="chrome", GREY="silver").get(m, "dark")
def seen(V, F):
    """Which triangles can be seen from outside, at or above the height of the car."""
    tree = BVHTree.FromPolygons(V.tolist(), F.tolist(), epsilon=0.); c = V[F].mean(1); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15; hit = np.zeros(len(F), bool); r = np.random.default_rng(1)
    k = np.arange(90) + .5; z = 1 - 1.15 * k / 90; a = k * 2.399963; D = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)
    for i in range(len(F)):
        d = D[r.permutation(90)[:36]]; s = np.sign(d @ n[i]); o = c[i] + n[i] * s[:, None] * 2e-4
        for p, q in zip(o, d):
            if tree.ray_cast(Vector(p), Vector(q))[0] is None: hit[i] = True; break
    return hit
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
def plates(V, F, M):
    """Our own number plates in place of the lettered ones."""
    for x, z, s in ((2.225, .52, 1), (-2.245, .99, -1)):
        n = len(V); V = np.r_[V, [[x, y * s, z + h] for y, h in ((-.26, -.055), (.26, -.055), (.26, .055), (-.26, .055))]]; F = np.r_[F, [[n, n + 1, n + 2], [n, n + 2, n + 3]]]; M = np.r_[M, ["plate"] * 2]
    return V, F, M
if __name__ == "__main__":
    V, F, M, W = read(); near = V[F].mean(1); left = near[:, 1] > 0; front = near[:, 0] > 0; print("triangles", len(F), flush=True)
    body = np.where(~W)[0]; wheel = np.where(W & left & front)[0]; body = body[seen(V, F[~W])]; hub = V[F[wheel]].reshape(-1, 3); lo, hi = hub.min(0), hub.max(0); hub = (lo + hi) / 2; r = (hi[2] - lo[2]) / 2; hub[2] = lo[2] + r
    wheel = wheel[seen(V, F[wheel])]; wheel = wheel[near[wheel, 1] > lo[1] + .02]; back = V[F[W & left & ~front]][:, :, 0]; back = (back.min() + back.max()) / 2; print("seen from outside", len(body), len(wheel), flush=True)
    b = V[F[body]].reshape(-1, 3); x0, x1 = b[:, 0].min(), b[:, 0].max(); s = LENGTH / (x1 - x0); at = np.array([(x0 + x1) / 2, 0, lo[2]]); out = {}
    c = (near[body] - at) * s; body = body[~(np.isin(M[body], ["chrome", "silver"]) & (c[:, 0] > 2.2) & (abs(c[:, 1]) < .13) & (c[:, 2] > .80) & (c[:, 2] < .98))]      # no emblem
    for d in range(4):
        v, f, m = lighter(V, F[body], M[body], LEVELS[d], (0, .03, .12, .30)[d]); v, f, m = plates(v, f, m) if d < 3 else (v, f, m); out.update({f"P{d}": np.float32((v - at) * s), f"F{d}": np.int32(f), f"M{d}": m})
        v, f, m = lighter(V, F[wheel], M[wheel], WHEEL[d], (0, .03, .10, .20)[d]); k = v[f][:, :, 1].min(1) > lo[1] + (hi[1] - lo[1]) * .6; f, m = f[k], m[k]; v[:, 1] = np.minimum(v[:, 1], hi[1]); out.update({f"p{d}": np.float32((v - hub) * s), f"f{d}": np.int32(f), f"m{d}": m}); print("level", d, len(out[f"F{d}"]), len(f), flush=True)
    np.savez_compressed(sys.argv[-1], hubs=np.float32([((x - at[0]) * s, hub[1] * s, r * s) for x in (hub[0], back)]), **out); q = np.float32(out["P0"]); print("size", q.min(0), q.max(0), "radius", r * s)

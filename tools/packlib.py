"""Shared baking code: textures (BC5/BC7 with mips), materials, LODs, meshlets and the pack writer.
Needs numpy, scipy, opencv, meshoptimizer, etcpak."""
import json, os, sys, struct, time
import cv2, etcpak, numpy as np, meshoptimizer as mo
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from meshoptimizer._loader import lib
import ctypes as ct
_z, _f, _p = ct.c_size_t, ct.c_float, ct.c_void_p  # the 0.2.30a0 bindings leave this one undeclared
lib.meshopt_simplifyWithAttributes.restype = _z
lib.meshopt_simplifyWithAttributes.argtypes = [_p, _p, _z, _p, _z, _z, _p, _z, _p, _z, _p, _z, _f, ct.c_uint, _p]
SRC, OUT = sys.argv[1], sys.argv[2]
APT, FAC = "modular_urban_apartments_facade", "modular_factory_facade"
# Class ids of the semantic image; the full list is in python/streetloom/__init__.py.
CLS = dict(road=1, sidewalk=2, building=3, wall=4, fence=5, pole=6, light=7, sign=8, vegetation=9, terrain=10, person=12, car=14, truck=15, bus=16, static=20, dynamic=21, other=22, roadline=24)
ALPHA, WORLD_UV, TINT, GLASS, PAINT, TWO_SIDED, EMISSIVE, MACRO = 1, 2, 4, 8, 16, 32, 64, 128

# ---------- textures and materials ----------
textures, tex_blob, tex_key = [], bytearray(), {}
def srgb2lin(x): return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
def lin2srgb(x): return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - .055)
def add_tex(key, img, kind, size):
    """img: RGBA uint8. kind: color (sRGB BC7), normal (BC5), data (BC7)."""
    if key in tex_key: return tex_key[key]
    cache = f"{SRC}/texcache/{key.replace('/', '_')}_{kind}_{size}.npz"
    if os.path.exists(cache):
        z = np.load(cache); textures.append((size, size, int(z["m"]), {"color": 0, "normal": 1, "data": 2}[kind], len(tex_blob), z["b"].size)); tex_blob.extend(z["b"].tobytes())
        tex_key[key] = len(textures) - 1; return tex_key[key]
    if img.shape[:2] != (size, size): img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    f = img.astype(np.float32) / 255
    if kind == "color": f[..., :3] = srgb2lin(f[..., :3])
    cover = (f[..., 3] > .5).mean(); mips, off = 0, len(tex_blob)
    while True:
        o = f.copy()
        if kind == "color":
            if cover < .999 and mips:  # keep alpha-test coverage stable down the chain
                lo, hi = .5, 8.
                for _ in range(12):
                    m = (lo + hi) / 2
                    if (o[..., 3] * m > .5).mean() < cover: lo = m
                    else: hi = m
                o[..., 3] = np.clip(o[..., 3] * hi, 0, 1)
            o[..., :3] = lin2srgb(o[..., :3])
        if kind == "normal":
            n = o[..., :3] * 2 - 1; o[..., :3] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6) * .5 + .5
        b = np.ascontiguousarray(np.clip(o * 255 + .5, 0, 255).astype(np.uint8)); s = b.shape[0]
        tex_blob.extend(etcpak.compress_bc5(b.tobytes(), s, s) if kind == "normal" else etcpak.compress_bc7(b.tobytes(), s, s, None))
        mips += 1
        if s == 4: break
        f = f.reshape(s // 2, 2, s // 2, 2, 4).mean((1, 3))
    textures.append((size, size, mips, {"color": 0, "normal": 1, "data": 2}[kind], off, len(tex_blob) - off))
    os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez(cache, m=mips, b=np.frombuffer(tex_blob[off:], np.uint8))
    tex_key[key] = len(textures) - 1
    return tex_key[key]
def load(path, alpha=None):
    i = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGBA)
    if alpha:
        a = cv2.imread(alpha, cv2.IMREAD_UNCHANGED); a = a if a.ndim == 2 else a[..., 0]
        if a.dtype == np.uint16: a = (a >> 8).astype(np.uint8)
        i[..., 3] = cv2.resize(a, i.shape[1::-1], interpolation=cv2.INTER_AREA)
        m = i[..., 3] < 128; i[m, :3] = i[~m, :3].mean(0).astype(np.uint8)  # no dark fringe
    return i
NOTEX = 0xffffffff
materials, mat_key = [], {}
def add_mat(key, cls, flags=0, tint=(1, 1, 1), rough=1., metal=1., nscale=1., uv=1., tex=(NOTEX,) * 3, cutoff=0., glow=NOTEX, emit=0.):
    if key not in mat_key:
        mat_key[key] = len(materials)
        materials.append(struct.pack("4f4f4I2IfI", *tint, cutoff, rough, metal, nscale, uv, *tex, glow, CLS[cls], flags, emit, 0))
    return mat_key[key]
def world_mat(name, cls, metres, size, flags=0, tint=(1, 1, 1), key=None):
    p = f"{SRC}/ph/textures/{name}/"
    t = (add_tex(name + "c", load(p + "Diffuse.jpg"), "color", size), add_tex(name + "n", load(p + "nor_gl.jpg"), "normal", size), add_tex(name + "a", load(p + "arm.jpg"), "data", size))
    return add_mat(key or name, cls, flags | WORLD_UV, tint, uv=1 / metres, tex=t)

# ---------- geometry ----------
class Gltf:
    T = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    def __init__(s, name):
        s.name, s.dir = name, f"{SRC}/ph/models/{name}"; s.d = json.load(open(f"{s.dir}/{name}.gltf"))
        s.b = np.memmap(f"{s.dir}/{s.d['buffers'][0]['uri']}", np.uint8, "r"); s.nodes = {n["name"]: n for n in s.d["nodes"] if "mesh" in n}
    def acc(s, i):
        a = s.d["accessors"][i]; v = s.d["bufferViews"][a["bufferView"]]; c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]; t = s.T[a["componentType"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0); assert v.get("byteStride", 0) in (0, c * t().nbytes)
        return np.frombuffer(s.b[o:o + a["count"] * c * t().nbytes].tobytes(), t).reshape(-1, c)
    def mat(s, i, cls, size, flags=0, **k):
        m = s.d["materials"][i]; pbr = m.get("pbrMetallicRoughness", {}); key = f"{s.name}/{m['name']}/{cls}/{flags}"
        if key in mat_key: return mat_key[key]
        if m.get("alphaMode") == "BLEND" and not flags & ALPHA:
            return add_mat(key, cls, GLASS, (.02, .025, .03), .06, 0.)
        def tx(t, kind, alpha=None):
            if not t: return NOTEX
            u = s.d["images"][s.d["textures"][t["index"]]["source"]]["uri"]; return add_tex(f"{s.name}/{u}", load(f"{s.dir}/{u}", alpha), kind, size)
        t = (tx(pbr.get("baseColorTexture"), "color", k.pop("alpha", None)), tx(m.get("normalTexture"), "normal"), tx(pbr.get("metallicRoughnessTexture"), "data"))
        return add_mat(key, cls, flags, tex=t, **k)
    def prims(s, name, at=(0, 0, 0), only=None, own_place=False):
        n = s.nodes[name]
        for p in s.d["meshes"][n["mesh"]]["primitives"]:
            if only is not None and p["material"] not in only: continue
            P, N, U = (s.acc(p["attributes"][k]).astype(np.float32) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
            if "rotation" in n:
                x, y, z, w = n["rotation"]; R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)
                P, N = P @ R.T, N @ R.T
            P = P + np.float32(at) + (np.float32(n.get("translation", (0, 0, 0))) if own_place else 0)
            yield p["material"], zup(P), zup(N), U, s.acc(p["indices"]).reshape(-1, 3).astype(np.uint32)
def zup(v): return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
def simplify(P, N, U, I, target, err, prune=False, sloppy=False, shape_only=False):
    dst = np.zeros(I.size, np.uint32); e = np.zeros(1, np.float32); P = np.ascontiguousarray(P, np.float32)
    if sloppy: c = mo.simplify_sloppy(dst, I.ravel(), P, target_index_count=target * 3, target_error=1., result_error=e)
    elif shape_only:  # far levels: silhouettes matter, texture stretch does not; weld seams first
        _, first, inv = np.unique(np.round(P, 4), axis=0, return_index=True, return_inverse=True); I = first[inv.reshape(-1)][I].astype(np.uint32); I = np.ascontiguousarray(I[(I[:, 0] != I[:, 1]) & (I[:, 1] != I[:, 2]) & (I[:, 0] != I[:, 2])]); sc = mo.simplify_scale(P)
        c = mo.simplify(dst, I.ravel(), P, target_index_count=target * 3, target_error=err / sc, options=mo.SIMPLIFY_PRUNE, result_error=e)
    else:
        A = np.ascontiguousarray(np.c_[N, U], np.float32)
        c = mo.simplify_with_attributes(dst, I.ravel(), P, A, np.float32([.35] * 3 + [.4] * 2), target_index_count=target * 3, target_error=err, options=mo.SIMPLIFY_PRUNE if prune else 0, result_error=e)
    return dst[:c].reshape(-1, 3), float(e[0]) * mo.simplify_scale(P)

def cluster(P, N, U, I, g):
    """Far level: snaps vertices to a grid of g metres (so the error is bounded by the cell), then removes what became flat."""
    lo = P.min(0); key = np.c_[np.floor((P - lo) / g + .5).astype(np.int64), (np.abs(N).argmax(1) * 2 + (N[np.arange(len(N)), np.abs(N).argmax(1)] > 0))]
    used = np.unique(I); _, first, inv = np.unique(key[used], axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1)
    n = len(first); mean = np.stack([np.bincount(inv, P[used][:, k], n) for k in range(3)], 1) / np.bincount(inv, minlength=n)[:, None]
    d = np.linalg.norm(P[used] - mean[inv], axis=1); order = np.lexsort((d, inv)); rep = used[order[np.searchsorted(inv[order], np.arange(n))]]
    m = np.zeros(len(P), np.uint32); m[used] = rep[inv]; J = m[I]; a = np.linalg.norm(np.cross(P[J[:, 1]] - P[J[:, 0]], P[J[:, 2]] - P[J[:, 0]]), axis=1); J = np.unique(np.ascontiguousarray(J[a > g * g * .02]), axis=0)
    if len(J) < 3: return J[:0].astype(np.uint32), g
    return simplify(P, N, U, J.astype(np.uint32), 2, g * .4)[0], g

meshes, meshlets, vbuf, tbuf, nv, nt = [], [], [], [], 0, 0
def oct8(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9); o = n[:, :2].copy(); m = n[:, 2] < 0
    o[m] = (1 - np.abs(n[m][:, 1::-1])) * np.where(n[m][:, :2] >= 0, 1, -1); return np.round(np.clip(o, -1, 1) * 127).astype(np.int8)
def add_mesh(name, lods):
    """lods: list of (error in metres, [(material, P, N, U, I)])."""
    global nv, nt
    allp = np.concatenate([q[1][np.unique(q[4])] for q in lods[0][1]]); lo, hi = allp.min(0), allp.max(0)
    for _, ps in lods[1:]:
        for q in ps:
            if len(q[4]): lo, hi = np.minimum(lo, q[1][np.unique(q[4])].min(0)), np.maximum(hi, q[1][np.unique(q[4])].max(0))
    ext = np.maximum(hi - lo, 1e-6); table = []
    for err, ps in lods:
        first, tris = len(meshlets), 0
        for mat, P, N, U, I in ps:
            if not len(I): continue
            two = struct.unpack("16I", materials[mat])[13] & TWO_SIDED; tris += len(I)
            opt = np.zeros(I.size, np.uint32); mo.optimize_vertex_cache(opt, np.ascontiguousarray(I.ravel()), vertex_count=len(P)); I = opt.reshape(-1, 3)
            used = np.unique(I); ul, ue = U[used].min(0), np.maximum(np.ptp(U[used], 0), 1e-6); groups, cur, m = [], {}, []
            for t in I.tolist():
                new = [v for v in t if v not in cur]
                if len(cur) + len(set(new)) > 64 or len(m) == 124: groups.append((cur, m)); cur, m = {}, []
                m.append(tuple(cur.setdefault(v, len(cur)) for v in t))
            groups.append((cur, m))
            for vs, m in groups:
                v = np.fromiter(vs, np.int64, len(vs)); p = P[v]; t = np.array(m, np.uint32); c = (p.min(0) + p.max(0)) / 2; r = np.linalg.norm(p - c, axis=1).max()
                fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); l = np.linalg.norm(fn, axis=1); fn = fn[l > 1e-12] / l[l > 1e-12][:, None]
                ax, cut = np.float32([0, 0, 1]), 1.
                if len(fn) and not two:
                    a = fn.sum(0); a /= max(np.linalg.norm(a), 1e-9); d = (fn @ a).min()
                    if d > .1: ax, cut = a, float(np.sqrt(max(1 - d * d, 0.)))
                meshlets.append(struct.pack("4f4f4f4I", *c, r * 1.0001 + 1e-5, *ax, min(cut + 2e-3, 1.), *ul, *ue, nv, nt, len(v) | len(t) << 8, mat))
                q = np.zeros(len(v), np.dtype([("p", "<u2", 3), ("n", "i1", 2), ("uv", "<u2", 2), ("pad", "<u4")]))
                q["p"] = np.round((p - lo) / ext * 65535); q["n"] = oct8(N[v]); q["uv"] = np.round((U[v] - ul) / ue * 65535); vbuf.append(q.tobytes())
                tbuf.append((t[:, 0] | t[:, 1] << 8 | t[:, 2] << 16).astype("<u4").tobytes()); nv += len(v); nt += len(t)
        table.append((first, len(meshlets) - first, float(err), tris))
    c = (lo + hi) / 2; r = np.linalg.norm(hi - lo) / 2; table += [(0, 0, 0., 0)] * (6 - len(table))
    meshes.append((name, struct.pack("32s4f4f4f", name.encode(), *c, r, *lo, float(len(lods)), *ext, 0.) + b"".join(struct.pack("2IfI", *x) for x in table)))
    print(f"{name:<16} size {np.round(hi - lo, 2).tolist()}  tris {[x[3] for x in table[:len(lods)]]}  err {[round(x[2], 3) for x in table[:len(lods)]]}", flush=True)
def auto_lods(ps, ratios=(1, .3, .1, .035, .012), errs=(0, .01, .04, .12, .35), first=None):
    out = []
    for ratio, e in zip(ratios, errs):
        level, worst = [], 0.
        for mat, P, N, U, I in ps:
            tgt = max(int(len(I) * ratio * (first or 1)), 2)
            if e >= .03: J, w = cluster(P, N, U, I, e); worst = max(worst, w)
            elif tgt < len(I): J, w = simplify(P, N, U, I, tgt, e or .005); worst = max(worst, w)
            else: J = I
            level.append((mat, P, N, U, J))
        n = sum(len(q[4]) for q in level)
        if out and n > .8 * sum(len(q[4]) for q in out[-1][1]): continue
        out.append((max(min(worst, e), out[-1][0] * 1.5 if out else 0.), level))  # attribute error is not in metres: report the allowed deviation
    return out


# ---------- sky and output ----------
skies = []
def add_sky(path, level, width=1024, grey=0.):
    """Splits an HDR panorama into a directional sun, SH ambient and an RGB9E5 texture. `level` = wanted light on flat ground (irradiance / pi)."""
    hdr = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64); hdr = cv2.resize(hdr, (2048, 1024), interpolation=cv2.INTER_AREA) if hdr.shape[1] > 2048 else hdr; h, w = hdr.shape[:2]
    th, ph = np.meshgrid((np.arange(h) + .5) / h * np.pi, (np.arange(w) + .5) / w * 2 * np.pi, indexing="ij"); D = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); dw = np.sin(th) * (np.pi / h) * (2 * np.pi / w)
    if grey: hdr = hdr * (1 - grey) + (hdr @ [.2126, .7152, .0722])[..., None] * np.float64([.82, .95, 1.25]) * grey
    up = D[..., 2] > 0; hdr *= level * np.pi / ((hdr @ [.2126, .7152, .0722])[up] * (D[..., 2] * dw)[up]).sum()
    lum = np.where(up, hdr @ [.2126, .7152, .0722], 0); i = np.unravel_index(lum.argmax(), lum.shape); mask = (D @ D[i]) > np.cos(np.radians(3.)); sun = (hdr[mask] * dw[mask][:, None]).sum(0); sd = (D[mask] * (lum * dw)[mask][:, None]).sum(0); sd /= np.linalg.norm(sd)
    ringm = ((D @ D[i]) > np.cos(np.radians(6.))) & ~mask; sky = hdr.copy(); ring = hdr[ringm].mean(0); sky[mask] = ring; sun = np.maximum(sun - ring * dw[mask].sum(), 0); amb = (sky[up] * (D[..., 2] * dw)[up][:, None]).sum(0) / np.pi
    ground = (amb * np.pi + sun * sd[2]) / np.pi * np.float64([.16, .155, .145]); low = np.clip(-D[..., 2] / .03, 0, 1)[..., None]; sky = sky * (1 - low) + ground * low
    Y = np.stack([.282095 * np.ones_like(th), .488603 * D[..., 1], .488603 * D[..., 2], .488603 * D[..., 0], 1.092548 * D[..., 0] * D[..., 1], 1.092548 * D[..., 1] * D[..., 2], .315392 * (3 * D[..., 2] ** 2 - 1), 1.092548 * D[..., 0] * D[..., 2], .546274 * (D[..., 0] ** 2 - D[..., 1] ** 2)], -1)
    sh = np.einsum("hwk,hwc,hw->kc", Y, sky, dw) * np.array([np.pi] + [2 * np.pi / 3] * 3 + [np.pi / 4] * 5)[:, None] / np.pi
    s = cv2.resize(sky.astype(np.float32), (width, width // 2), interpolation=cv2.INTER_AREA); off, mips = len(tex_blob), 0
    while True:
        c = np.clip(s, 0, 65408); e = np.maximum(np.floor(np.log2(np.maximum(c.max(-1), 1e-9))), -16) + 16; den = 2. ** (e - 24); e += np.floor(c.max(-1) / den + .5) == 512; den = 2. ** (e - 24)
        q = np.floor(c / den[..., None] + .5).astype(np.uint32); tex_blob.extend((q[..., 0] | q[..., 1] << 9 | q[..., 2] << 18 | e.astype(np.uint32) << 27).astype("<u4").tobytes()); mips += 1
        if s.shape[0] == 4: break
        s = s.reshape(s.shape[0] // 2, 2, s.shape[1] // 2, 2, 3).mean((1, 3))
    textures.append((width, width // 2, mips, 3, off, len(tex_blob) - off))
    skies.append(struct.pack("4f4f", *sd, float(len(textures) - 1), *sun, level) + b"".join(struct.pack("4f", *c, 0) for c in sh)); print("sky", os.path.basename(path), "sun", sd.round(2), sun.round(3), "ambient", amb.round(3), flush=True)
def write_pack(part=380_000_000):
    """Writes OUT, OUT.1, ... : one pack cut into parts small enough to copy one by one."""
    sections = [b"".join(m[1] for m in meshes), b"".join(meshlets), b"".join(vbuf), b"".join(tbuf), b"".join(materials), b"".join(struct.pack("4I2Q", *t) for t in textures), b"".join(skies), tex_blob]
    pos = 16 + 16 * len(sections); table = []
    for s in sections: pos = (pos + 255) & ~255; table.append((pos, len(s))); pos += len(s)
    head = struct.pack("4sIQ", b"LSPK", 1, len(sections)) + b"".join(struct.pack("2Q", *t) for t in table); at, n, f = 0, 0, open(OUT, "wb")
    def put(b):
        nonlocal at, n, f
        b = memoryview(b)
        while len(b):
            room = part - at
            if room == 0: f.close(); n += 1; at = 0; f = open(f"{OUT}.{n}", "wb"); continue
            f.write(b[:room]); at += min(room, len(b)); b = b[room:]
    done = len(head); put(head)
    for (o, l), s in zip(table, sections): put(b"\0" * (o - done)); put(s); done = o + l
    f.close(); print(f"{len(meshes)} meshes, {len(meshlets)} meshlets, geometry {sum(map(len, sections[:4])) / 1e6:.0f} MB, {len(materials)} materials, {len(textures)} textures {len(tex_blob) / 1e6:.0f} MB, {n + 1} parts, {done / 1e6:.0f} MB")

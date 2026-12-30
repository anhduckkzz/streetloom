"""Writer for the detail pack, assets/detail.lsp: textures and models added to the city pack when it is loaded (Pack::open in src/pack.rs). Needs numpy and opencv."""
import struct
import cv2, numpy as np
NOTEX = 0xffffffff
ALPHA, WORLD_UV, TINT, GLASS, PAINT, TWO_SIDED = 1, 2, 4, 8, 16, 32
W4 = np.float32([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64]) / 64
def srgb2lin(x): return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
def lin2srgb(x): return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - .055)
def blocks(a): h, w, c = a.shape; return a.reshape(h // 4, 4, w // 4, 4, c).swapaxes(1, 2).reshape(-1, 16, c)
def put(words, at, v, n):
    """Writes n bits of v at bit `at` of each block; words: (blocks, 2) uint64."""
    v = v.astype(np.uint64); k, s = at // 64, at % 64; words[:, k] |= v << np.uint64(s)
    if s + n > 64: words[:, k + 1] |= v >> np.uint64(64 - s)
def bc7(img):
    """Mode 6 of BC7: one line through colour and alpha per block, 16 steps. img: RGBA uint8."""
    out = []
    for part in np.array_split(blocks(img).astype(np.float32), max(1, img.shape[0] * img.shape[1] // 16 // 32768)):
        m = part.mean(1, keepdims=True); d = part - m; cov = np.einsum("bik,bil->bkl", d, d); v = np.full((len(part), 4), .5, np.float32) + np.float32([.01, .02, 0, .03])
        for _ in range(8): v = np.einsum("bkl,bl->bk", cov, v); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        t = np.einsum("bik,bk->bi", d, v); lo, hi = m[:, 0] + v * t.min(1)[:, None], m[:, 0] + v * t.max(1)[:, None]; best = None
        for again in range(2):
            for p in range(4):
                q = [np.clip(np.round((np.clip(e, 0, 255) - b) / 2), 0, 127) for e, b in ((lo, p & 1), (hi, p >> 1))]; e0, e1 = q[0] * 2 + (p & 1), q[1] * 2 + (p >> 1)
                pal = e0[:, None] + (e1 - e0)[:, None] * W4[None, :, None]; dist = ((part[:, :, None] - pal[:, None]) ** 2).sum(-1); i = dist.argmin(-1); err = np.take_along_axis(dist, i[..., None], -1)[..., 0].sum(1); new = (err, q[0], q[1], np.full(len(part), p), i)
                if best is None: best = [a.copy() for a in new]
                else:
                    b = err < best[0]
                    for a, n in zip(best, new): a[b] = n[b]
            w = W4[best[4]]; a, b, c = ((1 - w) ** 2).sum(1), (w * (1 - w)).sum(1), (w * w).sum(1); det = a * c - b * b; ok = det > 1e-3; x, y = np.einsum("bi,bik->bk", 1 - w, part), np.einsum("bi,bik->bk", w, part); s = np.where(ok, det, 1)[:, None]
            lo, hi = np.where(ok[:, None], (c[:, None] * x - b[:, None] * y) / s, lo), np.where(ok[:, None], (a[:, None] * y - b[:, None] * x) / s, hi)
        _, q0, q1, p, i = best; p0, p1 = p & 1, p >> 1; f = i[:, 0] > 7; q0, q1 = np.where(f[:, None], q1, q0), np.where(f[:, None], q0, q1); p0, p1 = np.where(f, p1, p0), np.where(f, p0, p1); i = np.where(f[:, None], 15 - i, i)
        o = np.zeros((len(part), 2), np.uint64); put(o, 0, np.full(len(part), 64), 7); at = 7
        for k in range(4):
            for q in (q0, q1): put(o, at, q[:, k], 7); at += 7
        put(o, 63, p0, 1); put(o, 64, p1, 1); at = 65
        for k in range(16): n = 3 if k == 0 else 4; put(o, at, i[:, k], n); at += n
        out.append(o)
    return np.concatenate(out).tobytes()
def bc5(img):
    b = blocks(img[..., :2]).astype(np.float32); o = np.zeros((len(b), 2), np.uint64)
    for c in range(2):
        v = b[..., c]; hi, lo = v.max(1), v.min(1); same = hi == lo; s = np.round((hi[:, None] - v) / np.where(same, 1, hi - lo)[:, None] * 7).astype(np.int64); i = np.where(s == 0, 0, np.where(s == 7, 1, s + 1)); i[same] = 0
        put(o, 64 * c, hi, 8); put(o, 64 * c + 8, lo, 8)
        for k in range(16): o[:, c] |= i[:, k].astype(np.uint64) << np.uint64(16 + 3 * k)
    return o.tobytes()
def encode(img, kind):
    """All levels of a square RGBA uint8 picture. kind: color (sRGB), normal, data."""
    f = img.astype(np.float32) / 255; out = []; mips = 0; cover = (f[..., 3] > .5).mean()
    if kind == "color": f[..., :3] = srgb2lin(f[..., :3])
    while True:
        o = f.copy()
        if kind == "color":
            if cover < .999 and mips:                                       # the same share of the leaf stays opaque in every level
                a, b = .5, 8.
                for _ in range(12):
                    m = (a + b) / 2
                    if (o[..., 3] * m > .5).mean() < cover: a = m
                    else: b = m
                o[..., 3] = np.clip(o[..., 3] * b, 0, 1)
            o[..., :3] = lin2srgb(o[..., :3])
        if kind == "normal": n = o[..., :3] * 2 - 1; o[..., :3] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6) * .5 + .5
        b = np.clip(o * 255 + .5, 0, 255).astype(np.uint8); out.append(bc5(b) if kind == "normal" else bc7(b)); mips += 1; n = len(b)
        if n == 4: break
        if kind == "color" and cover < .999: w = f[..., 3:] + 1e-4; g = np.concatenate([f[..., :3] * w, f[..., 3:]], -1).reshape(n // 2, 2, n // 2, 2, 4).mean((1, 3)); g[..., :3] /= w.reshape(n // 2, 2, n // 2, 2, 1).mean((1, 3)); f = g
        else: f = f.reshape(n // 2, 2, n // 2, 2, 4).mean((1, 3))
    return len(img), mips, {"color": 0, "normal": 1, "data": 2}[kind], b"".join(out)
class Detail:
    def __init__(s): s.mats, s.meshes, s.lets, s.verts, s.tris, s.tex, s.blob, s.nv, s.nt = [], [], [], [], [], [], bytearray(), 0, 0
    def texture(s, img, kind):
        """img: RGBA uint8, square, or what `encode` made of it."""
        size, mips, k, data = img if isinstance(img, tuple) else encode(img, kind); at = len(s.blob); s.blob += data
        s.tex.append(struct.pack("4I2Q", size, size, mips, k, at, len(data))); return len(s.tex) - 1
    def material(s, cls, flags=0, tint=(1, 1, 1), rough=1., metal=1., nscale=1., uv=1., tex=(NOTEX,) * 3, cutoff=0., lamp=0): s.mats.append(struct.pack("4f4f4I2IfI", *tint, cutoff, rough, metal, nscale, uv, *tex, NOTEX, cls, flags, 0., lamp)); return len(s.mats) - 1
    def mesh(s, name, lods):
        """lods: [(error in metres, [(material, P, N, UV, triangles)])]; triangles that follow each other should be near each other."""
        used = [P[np.unique(I)] for _, q in lods for _, P, _, _, I in q if len(I)]; lo, hi = np.min([p.min(0) for p in used], 0), np.max([p.max(0) for p in used], 0); ext = np.maximum(hi - lo, 1e-6); mid = (lo + hi) / 2; far = max(np.linalg.norm(p - mid, axis=1).max() for p in used); table = []
        for err, q in lods:
            first = len(s.lets); total = 0
            for mat, P, N, U, I in q:
                if not len(I): continue
                total += len(I); used = np.unique(I); a, e = U[used].min(0), np.maximum(np.ptp(U[used], 0), 1e-6); groups, cur, m = [], {}, []
                for t in I.tolist():
                    if len(cur) + sum(v not in cur for v in t) > 64 or len(m) == 124: groups.append((cur, m)); cur, m = {}, []
                    m.append([cur.setdefault(v, len(cur)) for v in t])
                groups.append((cur, m))
                for cur, m in groups:
                    v = np.fromiter(cur, np.int64); p = P[v]; c = (p.min(0) + p.max(0)) / 2; o = np.zeros(len(v), np.dtype([("p", "<u2", 3), ("n", "i1", 2), ("uv", "<u2", 2), ("pad", "<u4")])); assert o.itemsize == 16
                    n = N[v] / np.maximum(np.abs(N[v]).sum(1, keepdims=True), 1e-9); k = n[:, :2].copy(); d = n[:, 2] < 0; k[d] = (1 - np.abs(n[d][:, 1::-1])) * np.where(n[d][:, :2] >= 0, 1, -1)
                    o["p"], o["n"], o["uv"] = np.round((p - lo) / ext * 65535), np.round(np.clip(k, -1, 1) * 127), np.round(np.clip((U[v] - a) / e, 0, 1) * 65535); t = np.uint32(m)
                    s.lets.append(struct.pack("12f4I", *c, np.linalg.norm(p - c, axis=1).max() * 1.0001 + 1e-4, 0, 0, 1, 1, *a, *e, s.nv, s.nt, len(v) | len(t) << 8, mat)); s.verts.append(o.tobytes()); s.tris.append((t[:, 0] | t[:, 1] << 8 | t[:, 2] << 16).astype("<u4").tobytes()); s.nv += len(v); s.nt += len(t)
            table.append((first, len(s.lets) - first, err, total))
        s.meshes.append(struct.pack("32s12f", name.encode(), *mid, far, *lo, float(len(lods)), *ext, 0.) + b"".join(struct.pack("2IfI", *x) for x in table + [(0, 0, 0., 0)] * (6 - len(table)))); print(f"{name:<18} {ext.round(1).tolist()} m, triangles {[x[3] for x in table]}", flush=True)
    def poses(s, names, lods):
        """One mesh in many poses that share triangles and uv. lods: [(error in metres, [(material, P, N, UV, triangles)])] with P and N of the shape (poses, points, 3)."""
        code = lambda q: sum(((np.clip(q[:, k] * 64, 0, 63).astype(np.int64) >> b) & 1) << (3 * b + k) for k in range(3) for b in range(6)); used = [P[:, np.unique(I)] for _, q in lods for _, P, _, _, I in q if len(I)]; lo, hi = np.min([p.min(1) for p in used], 0), np.max([p.max(1) for p in used], 0); ext = np.maximum(hi - lo, 1e-6); mid = (lo + hi) / 2; far = np.max([np.linalg.norm(p - mid[:, None], axis=2).max(1) for p in used], 0); table = [[] for _ in names]
        for err, q in lods:
            plan = []
            for mat, P, N, U, I in q:
                if not len(I): continue
                c = P[-1][I].mean(1); I = I[np.argsort(code((c - c.min(0)) / np.maximum(np.ptp(c, 0).max(), 1e-6)), kind="stable")]; cur, m = {}, []; groups = []
                for t in I.tolist():
                    if len(cur) + sum(v not in cur for v in t) > 64 or len(m) == 124: groups.append((cur, m)); cur, m = {}, []
                    m.append([cur.setdefault(v, len(cur)) for v in t])
                groups.append((cur, m))
                for cur, m in groups: v = np.fromiter(cur, np.int64); t = np.uint32(m); a, e = U[v].min(0), np.maximum(np.ptp(U[v], 0), 1e-6); plan.append((mat, P[:, v], N[:, v], a, e, np.round((U[v] - a) / e * 65535), s.nt, len(t))); s.tris.append((t[:, 0] | t[:, 1] << 8 | t[:, 2] << 16).astype("<u4").tobytes()); s.nt += len(t)
            for k in range(len(names)):
                table[k].append((len(s.lets), len(plan), err, sum(x[7] for x in plan)))
                for mat, P, N, a, e, u, at, nt in plan:
                    p, n = P[k], N[k]; c = (p.min(0) + p.max(0)) / 2; o = np.zeros(len(p), np.dtype([("p", "<u2", 3), ("n", "i1", 2), ("uv", "<u2", 2), ("pad", "<u4")])); n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9); w = n[:, :2].copy(); d = n[:, 2] < 0; w[d] = (1 - np.abs(n[d][:, 1::-1])) * np.where(n[d][:, :2] >= 0, 1, -1); o["p"], o["n"], o["uv"] = np.round((p - lo[k]) / ext[k] * 65535), np.round(np.clip(w, -1, 1) * 127), u
                    s.lets.append(struct.pack("12f4I", *c, np.linalg.norm(p - c, axis=1).max() * 1.0001 + 1e-4, 0, 0, 1, 1, *a, *e, s.nv, at, len(p) | nt << 8, mat)); s.verts.append(o.tobytes()); s.nv += len(p)
        for k, name in enumerate(names): s.meshes.append(struct.pack("32s12f", name.encode(), *mid[k], far[k], *lo[k], float(len(lods)), *ext[k], 0.) + b"".join(struct.pack("2IfI", *x) for x in table[k] + [(0, 0, 0., 0)] * (6 - len(lods))))
        print(f"{names[0]}.. {len(names)} poses, triangles {[x[3] for x in table[0]]}", flush=True)
    def write(s, path):
        parts = [b"".join(x) for x in (s.mats, s.meshes, s.lets, s.verts, s.tris, s.tex)]; head = struct.pack("<4sI7Q", b"LSDT", 1, *map(len, parts), len(s.blob)); body = head + b"".join(parts); body += bytes(-len(body) % 256)
        with open(path, "wb") as f: f.write(body); f.write(s.blob)
        print(path, round((len(body) + len(s.blob)) / 1e6, 1), "MB")
if __name__ == "__main__":                                                      # how exact the packing is
    r = np.random.default_rng(0); a = cv2.GaussianBlur(r.integers(0, 256, (64, 64, 4), np.uint8), (0, 0), 3); a = np.clip((a.astype(float) - 127) * 5 + 127, 0, 255).astype(np.uint8); open("bc7_test.bin", "wb").write(bc7(a)); np.save("bc7_test.npy", a)

"""ASAM OpenCRG 1.2: the surface of a road as a fine grid along a curved line, for vehicle dynamics, tyres and test rigs.

    streetloom.opencrg.write(env.map, [12, 40, 41], "lane.crg", roughness="B")      # these lanes one after another
    g = streetloom.opencrg.read("lane.crg"); g.height(x, y); g.save("copy.crg", binary=False)

The shape of the road comes from the map. Its roughness does not: the roads of this simulator are smooth, so `roughness` adds one after ISO 8608, drawn from `seed`: "A" (very good), "B" (good), "C" (average) or "D" (poor).
The simulator writes and reads these files but does not drive on them."""
import math, re
import numpy as np

_ISO = {"A": 16e-6, "B": 64e-6, "C": 256e-6, "D": 1024e-6}                     # Gd(0.1 cycles/m) in m^3, the middle of each class

class Grid:
    """`z` (steps along, places across) in metres above the reference line, `v` the places across (positive: left), `phi` the heading of each step, `slope` and `bank` in m/m, `start` x, y, z, u of the first point, `du` the step."""
    def __init__(self, z, v, phi, du, start=(0., 0., 0., 0.), slope=None, bank=None, comment=""):
        self.z, self.v, self.phi, self.du, self.start, self.comment = np.asarray(z, float), np.asarray(v, float), np.asarray(phi, float), float(du), tuple(map(float, start)), comment; n = len(self.z); self.slope, self.bank = (np.zeros(n) if a is None else np.broadcast_to(np.asarray(a, float), (n,)).copy() for a in (slope, bank))
        # the first heading belongs to no step
        c = np.cumsum(np.stack([np.cos(self.phi[1:]), np.sin(self.phi[1:]), self.slope[1:]], 1) * self.du, 0); self.line = np.array(self.start[:3]) + np.concatenate([np.zeros((1, 3)), c])
    @property
    def u(self): return self.start[3] + np.arange(len(self.z)) * self.du
    @property
    def points(self):
        """x, y, z of every place of the grid."""
        h = np.r_[self.phi[1:2] if len(self.phi) > 1 else self.phi, (self.phi[1:-1] + self.phi[2:]) / 2, self.phi[-1:]]; n = np.stack([-np.sin(h), np.cos(h)], 1); p = self.line[:, None, :2] + self.v[None, :, None] * n[:, None]; return np.concatenate([p, (self.line[:, 2:3] + self.bank[:, None] * self.v + self.z)[..., None]], 2)
    def height(self, x, y):
        """Height of the road at a place, between the places of the grid. nan beside it."""
        p = self.line[:, :2]; i = int(np.hypot(*(p - (x, y)).T).argmin()); best = None
        for k in (i - 1, i):
            if not 0 <= k < len(p) - 1: continue
            d = p[k + 1] - p[k]; e = np.array([x, y]) - p[k]; L = float(np.hypot(*d)); t = float(d @ e) / L ** 2; side = float(d[0] * e[1] - d[1] * e[0]) / L; miss = max(-t, t - 1, 0.)
            if best is None or miss < best[0]: best = miss, k, min(max(t, 0.), 1.), side
        if best is None or best[0] > .5 or not self.v[0] - 1e-9 <= best[3] <= self.v[-1] + 1e-9: return math.nan
        _, k, t, s = best; z = [np.interp(s, self.v, self.z[j]) + self.bank[j] * s + self.line[j, 2] for j in (k, k + 1)]; return float(z[0] * (1 - t) + z[1] * t)
    def save(self, path, binary=True):
        n, m = self.z.shape; even = m > 1 and np.allclose(np.diff(self.v), self.v[1] - self.v[0]); x, y, z, u = self.start; end = self.line[-1]; f = lambda k, v: f"{k:<25}= {v:.10g}\n"
        head = "$CT\n" + "".join(l[:72] + "\n" for l in (self.comment or "Road surface written by Streetloom").splitlines()) + "$!" + "*" * 70 + "\n$ROAD_CRG\n" + "".join(f(k, v) for k, v in (("REFERENCE_LINE_START_U", u), ("REFERENCE_LINE_START_X", x), ("REFERENCE_LINE_START_Y", y), ("REFERENCE_LINE_START_Z", z), ("REFERENCE_LINE_START_PHI", self.phi[1] if n > 1 else 0.), ("REFERENCE_LINE_END_U", u + (n - 1) * self.du), ("REFERENCE_LINE_END_X", end[0]), ("REFERENCE_LINE_END_Y", end[1]), ("REFERENCE_LINE_END_Z", end[2]), ("REFERENCE_LINE_END_PHI", self.phi[-1]), ("REFERENCE_LINE_INCREMENT", self.du), ("LONG_SECTION_V_RIGHT", self.v[0]), ("LONG_SECTION_V_LEFT", self.v[-1])) + ((("LONG_SECTION_V_INCREMENT", self.v[1] - self.v[0]),) if even else ()))
        cols = ["D:reference line phi,rad", "D:reference line slope,m/m", "D:reference line banking,m/m"] + ([f"D:long section {i + 1},m" for i in range(m)] if even else [f"D:long section at v = {v:.4f},m" for v in self.v]); head += "$!" + "*" * 70 + f"\n$KD_DEFINITION\n#:{'KDBI' if binary else 'LDFI'}\n" + "".join(c + "\n" for c in cols) + "$!" + "*" * 70 + "\n" + "$" * 80 + "\n"; a = np.column_stack([self.phi, self.slope, self.bank, self.z])
        with open(path, "wb") as o:
            if binary: raw = a.astype(">f8").tobytes(); o.write(b"".join(f"{l:<80}"[:80].encode("ascii", "replace") for l in head.splitlines())); o.write(raw + bytes(-len(raw) % 80))
            else: o.write(head.encode("ascii", "replace")); num = lambda v: f"{v:20.12f}" if math.isfinite(v) else f"{'*missing*':>20}"; [o.write(("".join(num(v) for v in r[i:i + 4]) + "\n").encode()) for r in a for i in range(0, len(r), 4)]
        return path
def read(path):
    """A Grid from a .crg file, text or binary. Places without a value at the edges are nan."""
    raw = open(path, "rb").read() if not isinstance(path, bytes) else path; wide = b"\n" not in raw[:400]; lines, at = [], 0
    while at < len(raw):
        e = at + 80 if wide else (raw.find(b"\n", at) + 1 or len(raw)); l = raw[at:e].decode("latin1").rstrip("\r\n"); at = e; lines.append(l)
        if l.startswith("$$$$"): break
        if not wide and raw[at:at + 1] == b"": break
    part, head, cols, form, comment = "", {}, [], "LRFI", []
    for l in lines:
        if l.startswith("$$$$"): break
        if part.startswith("$CT") and not l.startswith("$"): comment.append(l.rstrip()); continue
        l = l.split("!")[0].rstrip() if not l.startswith("$!") else ""
        if l.startswith("$"): part = l.split()[0].upper()
        elif part == "$ROAD_CRG" and "=" in l: k, v = l.split("=", 1); head[k.strip().upper()] = float(v.split()[0])
        elif part.startswith("$KD_DEF"):
            if l.startswith("#:"): form = l[2:].strip().upper()[:4]
            elif l.upper().startswith("D:"): cols.append(l[2:].strip())
        elif part == "$ROAD_CRG_FILE" and l.strip(): raise ValueError("this file only points to another one: " + l.strip().strip("'"))
    if not cols or "REFERENCE_LINE_INCREMENT" not in head: raise ValueError("no OpenCRG file: it has no grid or no REFERENCE_LINE_INCREMENT")
    w = len(cols)
    if form[0] == "K":
        t = dict(KRBI=">f4", KDBI=">f8").get(form)
        if t is None: raise ValueError(f"numbers of the kind {form} are not supported")
        a = np.frombuffer(raw, t, (len(raw) - at) // np.dtype(t).itemsize, at).astype(float); a = a[:len(a) // w * w].reshape(-1, w)
    else:
        n = {"LRFI": 10, "LDFI": 20}.get(form)
        if n is None: raise ValueError(f"numbers of the kind {form} are not supported")
        vals = []
        for l in raw[at:].decode("latin1").splitlines():
            if l.startswith("$") or not l.strip(): continue
            for i in range(0, len(l.rstrip()), n): q = l[i:i + n].strip(); vals.append(math.nan if not q or q.startswith("*") else float(q))
        a = np.array(vals[:len(vals) // w * w]).reshape(-1, w)
    g = lambda k, d=0.: head.get(k, d); du = head["REFERENCE_LINE_INCREMENT"]; low = [c.lower() for c in cols]; find = lambda k: next((i for i, c in enumerate(low) if c.startswith("reference line " + k)), None); sec = [i for i, c in enumerate(low) if c.startswith("long section")]
    if "REFERENCE_LINE_END_U" in head: a = a[:round((head["REFERENCE_LINE_END_U"] - g("REFERENCE_LINE_START_U")) / du) + 1]                    # what fills the last record is no data
    if "at v" in low[sec[0]]: v = np.array([float(re.search(r"=\s*([-+.\deE]+)", cols[i]).group(1)) for i in sec])
    else: left = g("LONG_SECTION_V_LEFT", 0.); right = g("LONG_SECTION_V_RIGHT", -left); v = np.linspace(right, left, len(sec)) if "LONG_SECTION_V_LEFT" in head or "LONG_SECTION_V_RIGHT" in head else (np.arange(len(sec)) - (len(sec) - 1) / 2) * g("LONG_SECTION_V_INCREMENT", 1.)
    col = lambda k, d: a[:, find(k)].copy() if find(k) is not None else np.full(len(a), d); phi = col("phi", g("REFERENCE_LINE_START_PHI")); phi[0] = phi[1] if len(phi) > 1 and find("phi") is not None else phi[0]; slope = col("slope", g("REFERENCE_LINE_START_S")); slope[0] = 0. if np.isnan(slope[0]) else slope[0]
    return Grid(a[:, sec], v, phi, du, [g("REFERENCE_LINE_START_X"), g("REFERENCE_LINE_START_Y"), g("REFERENCE_LINE_START_Z"), g("REFERENCE_LINE_START_U")], slope, np.nan_to_num(col("banking", g("REFERENCE_LINE_START_B"))), "\n".join(comment).strip())
def rough(n, v, du, grade, seed=0):
    """Unevenness after ISO 8608 for `n` steps of `du` metres at the places `v` across: two tracks less alike the shorter the wave."""
    if grade not in _ISO: raise ValueError(f"roughness is one of {tuple(_ISO)}")
    r = np.random.default_rng(seed); N = 2 * max(n, round(100 / du)); k = np.fft.rfftfreq(N, du); ok = (k >= .011) & (k <= 2.83); amp = np.zeros(len(k)); amp[ok] = np.sqrt(_ISO[grade] * (k[ok] / .1) ** -2 * (k[1] - k[0])) / 2
    make = lambda: amp * (r.standard_normal(len(k)) + 1j * r.standard_normal(len(k))); w = make(); out = []
    for i in range(len(v)):
        if i: c = np.exp(-2 * np.pi * k * abs(v[i] - v[i - 1]) * .5); w = c * w + np.sqrt(1 - c * c) * make()
        out.append(np.fft.irfft(w, N)[:n] * N)
    return np.stack(out, 1)
def surface(m, lanes, du=.1, dv=.1, width=None, roughness=None, seed=0):
    """The surface of these lanes of the map, one after another, as a Grid in metres of the map file. `width`: metres across, that of the narrowest lane unless given."""
    lanes = [lanes] if isinstance(lanes, int) else list(lanes); p = []
    for a, b in zip(lanes, lanes[1:]):
        if b not in m.lanes[a]["next"]: raise ValueError(f"lane {b} does not follow lane {a}")
    for k in lanes:
        q = np.array(m.lanes[k]["points"], float)
        if p and m.repeats: q[:, :2] -= np.round((q[0, :2] - p[-1][-1, :2]) / m.size) * m.size
        p.append(q if not p else q[1:])
    p = np.concatenate(p) - np.array([*m.origin, 0.]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]; keep = np.r_[True, np.diff(s) > 1e-6]; p, s = p[keep], s[keep]; n = int(s[-1] / du) + 1; q = np.stack([np.interp(np.arange(n) * du, s, p[:, i]) for i in range(3)], 1); width = width or min(m.lanes[k]["width"] for k in lanes); c = max(1, round(width / 2 / dv)); v = np.arange(-c, c + 1) * dv
    d = np.diff(q, axis=0); phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); phi = np.r_[phi[:1], phi]; slope = np.r_[d[:1, 2], d[:, 2]] / du; return Grid(rough(n, v, du, roughness, seed) if roughness else np.zeros((n, len(v))), v, phi, du, (*q[0], 0.), slope, comment=f"Lanes {', '.join(map(str, lanes))} of a Streetloom map" + (f"\nroughness class {roughness} after ISO 8608, seed {seed}" if roughness else ""))
def write(m, lanes, path, du=.1, dv=.1, width=None, roughness=None, seed=0, binary=True): return surface(m, lanes, du, dv, width, roughness, seed).save(path, binary)

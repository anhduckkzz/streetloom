"""The vehicles: python tools/cars.py [OUT]   ->  src/cars.bin, which the engine puts in place of the pack's own car meshes.
A kind with a file in tools/models takes its shape from there (made by car_suv.py, car_models.py and car_levels.py; sources in THIRD_PARTY.md); the others are drawn by the code below.
Needs numpy and scipy only. x forward, y left, z up, metres.

A body is two lofts, each a stack of outlines seen from above: the lower body (sill to shoulder, closed by bonnet and boot) and the cabin (shoulder to roof edge, closed
by the roof). Place on a loft: s runs 0..1 around the front corner, 1..2 along the side, 2..3 around the rear corner; t runs from the bottom to the top edge. Lamps, grilles,
door gaps and handles are patches laid a few millimetres over the loft. Only the left half is drawn; the right one is its mirror image."""
import os, struct, sys
from multiprocessing import Pool, cpu_count
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
curve = lambda pts: PchipInterpolator(*np.float64(sorted(pts)).T, extrapolate=False)
def at(f, x): return f(np.clip(x, f.x[0], f.x[-1]))
step01 = lambda x: (lambda u: u * u * (3 - 2 * u))(np.clip(x, 0, 1))

# Materials: name -> (colour, roughness, metal, flags, emission, lamp). Lamp: which light of the car switches it (see shade.comp).
TINT, GLASS, PAINT, EMIT, NIGHT = 4, 8, 16, 64, 256
MATS = dict(paint=((.75,) * 3, .30, 0., PAINT | TINT, 0., 0), glass=((.010, .012, .014), .04, 0., GLASS, 0., 9), dark=((.016, .016, .018), .55, 0., 0, 0., 0), gloss=((.008, .008, .009), .12, 0., 0, 0., 0), chrome=((.60, .61, .63), .18, .95, 0, 0., 0),
            lens=((.075, .078, .085), .06, .3, GLASS, 0., 0), head=((.42, .435, .45), .08, .3, 0, 18., 1), tail=((.17, .005, .004), .08, 0., 0, 2.6, 2), left=((.30, .093, .007), .12, 0., 0, 7., 3), right=((.30, .093, .007), .12, 0., 0, 7., 4), back=((.55, .55, .57), .10, 0., 0, 3., 5),
            plate=((.62, .62, .58), .5, 0., 0, 0., 10), tyre=((.020, .020, .021), .85, 0., 0, 0., 0), rim=((.42, .43, .45), .28, .9, 0, 0., 0), disc=((.20, .20, .21), .4, .8, 0, 0., 0), white=((.70, .70, .68), .4, 0., 0, 0., 0), fixed=((.75,) * 3, .30, 0., PAINT, 0., 0))

MATS["reflector"] = ((.33,.009,.005),.20,.12,0,0.,0)
MATS["well"] = ((.010,.010,.011),1.,0.,0,0.,0)   # inside the wheel arches
MATS["silver"] = ((.34,.34,.35),.38,.6,0,0.,0)

class Loft:
    """Outline xf (front) .. xr (rear), half width w(x), depth and roundness of the corners, height lo(x) .. hi(x), and how far the skin lies inside the outline as a function of t."""
    def __init__(o, xf, xr, w, lo, hi, side, front, rear, corner=(.55, .45), p=(2.7, 2.7), q=(2.2, 2.2), arches=(), ra=0., crown=.06, lean=None):
        o.xf, o.xr, o.w, o.lo, o.hi, o.side, o.front, o.rear, o.corner, o.p, o.q, o.arches, o.ra, o.crown, o.lean = xf, xr, w, lo, hi, side, front, rear, corner, p, q, arches, ra, crown, lean
        o.ss = np.linspace(0, 3, 3001); o.sx = o.outline(o.ss)[0]
    def outline(o, s, xf=None, xr=None):
        s = np.asarray(s, float); xf = o.xf if xf is None else xf; xr = o.xr if xr is None else xr; (bf, br), (pf, pr), (qf, qr) = o.corner, o.p, o.q; a, b = xf - bf, xr + br
        c = lambda u: np.clip(u, 0, 1) * np.pi / 2; f, r = c(s), c(3 - s)
        x = np.where(s < 1, xf - bf * (1 - np.cos(f) ** (2 / qf)), np.where(s > 2, xr + br * (1 - np.cos(r) ** (2 / qr)), a + (b - a) * np.clip(s - 1, 0, 1)))
        y = np.where(s < 1, at(o.w, a) * np.sin(f) ** (2 / pf), np.where(s > 2, at(o.w, b) * np.sin(r) ** (2 / pr), at(o.w, x))); return x, y
    def s_of(o, x): return np.interp(-np.asarray(x, float), -o.sx, o.ss)
    def __call__(o, s, t=None, z=None, out=0., clip=True):
        """The point at (s, t), or at (s, height z), `out` metres outside the skin."""
        s = np.asarray(s, float); s, k = np.broadcast_arrays(s, t if z is None else z); xf = o.xf; xr = o.xr
        if o.lean: xf, xr = o.lean[0](k), o.lean[1](k)
        x, y = o.outline(s, xf, xr); e = 1e-3; (xa, ya), (xb, yb) = o.outline(np.clip(s - e, 0, 3), xf, xr), o.outline(np.clip(s + e, 0, 3), xf, xr); nx, ny = yb - ya, -(xb - xa); l = np.hypot(nx, ny) + 1e-12; nx, ny = nx / l, ny / l
        ny = np.where((s <= e) | (s >= 3 - e), 0, ny); nx = np.where(s <= e, 1, np.where(s >= 3 - e, -1, nx)); lo, hi = o.lo(x), o.hi(x); h = lo + (hi - lo) * k if z is None else k
        flare = 0.
        if clip:
            for a in o.arches: h = np.where(np.abs(x - a) < o.ra, np.maximum(h, np.sqrt(np.maximum(o.ra ** 2 - (x - a) ** 2, 0)) + o.wz), h); d = np.hypot(x - a, h - o.wz) - o.ra; flare = flare + .014 * np.exp(-(np.maximum(d, 0) / .045) ** 2) * ny ** 2
        u = np.clip((h - lo) / np.maximum(hi - lo, 1e-6), 0, 1); f = np.clip(nx, 0, 1) ** 2; r = np.clip(-nx, 0, 1) ** 2; ins = at(o.side, u) * (1 - f - r) + at(o.front, u) * f + at(o.rear, u) * r - flare - out
        return np.stack([x - nx * ins, np.maximum(y - ny * ins, 0), h], -1)

class Mesh:
    def __init__(o): o.parts = []                                    # (material, P, F, wheel)
    def grid(o, mat, P, flip=False, wheel=None, mirror=True):
        """P: (n, m, 3), or a function that gives the material of each cell (i, j)."""
        n, m = P.shape[:2]; i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"); a = i * m + j; q = np.stack([a, a + m, a + m + 1, a + 1], -1).reshape(-1, 4); names = np.array([mat(x, y) for x, y in zip(i.ravel(), j.ravel())]) if callable(mat) else np.full(len(q), mat)
        for k in dict.fromkeys(names):
            if k: f = q[names == k]; F = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]); o.add(k, P.reshape(-1, 3), F[:, ::-1] if flip else F, wheel, mirror)
    def add(o, mat, P, F, wheel=None, mirror=False):
        P = np.float64(P); F = np.asarray(F); T = P[F]; good = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 1e-9; F = F[good]
        if len(F): o.parts.append((mat, P, F, wheel))
        if len(F) and mirror: o.parts.append(({"left": "right"}.get(mat, mat), P * [1, -1, 1], F[:, ::-1], None if wheel is None else wheel))
    def patch(o, loft, mat, s, lo, hi, n=8, m=3, out=.004, z=True, mirror=True, right=False):
        """A piece of skin s[0]..s[1], between the heights lo and hi (numbers or functions of 0..1 along s)."""
        a = np.linspace(0, 1, n + 1); f = lambda v: np.broadcast_to(v(a) if callable(v) else v, a.shape); S = np.repeat((s[0] + (s[1] - s[0]) * a)[:, None], m + 1, 1); b = np.linspace(0, 1, m + 1); H = f(lo)[:, None] * (1 - b) + f(hi)[:, None] * b
        P = loft(S, z=H, out=out) if z else loft(S, t=H, out=out); o.grid(mat, P * [1, -1, 1] if right else P, mirror=mirror and not right, flip=right)
    def line(o, loft, pts, width=.007, out=.002, n=10, mat="dark", z=True):
        """A gap between panels through (s, height) points."""
        p = np.float64(pts); d = np.r_[0, np.cumsum(np.hypot(np.diff(p[:, 0]) * 1.5, np.diff(p[:, 1])))]; k = np.linspace(0, d[-1], n + 1); s, h = np.interp(k, d, p[:, 0]), np.interp(k, d, p[:, 1]); P = loft(s, z=h, out=out) if z else loft(s, t=h, out=out)
        N = loft(s, z=h, out=out + .1) - P if z else loft(s, t=h, out=out + .1) - P; T = np.gradient(P, axis=0); B = np.cross(N, T); B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-12; o.grid(mat, np.stack([P + B * width / 2, P - B * width / 2], 1), flip=True)
    def box(o, mat, c, d, r=.0, mirror=False, wheel=None, n=1):
        """A box, its edges cut by r."""
        c, d = np.float64(c), np.float64(d) / 2; r = min(r, d.min() * .95)
        if r <= 0: V = np.float64([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * d + c; F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]; o.add(mat, V, F, wheel, mirror); return
        u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 4 * (n + 1) + 1), np.linspace(-np.pi / 2, np.pi / 2, 2 * (n + 1) + 1), indexing="ij"); q = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], -1); P = c + np.where(np.abs(q) < 1e-9, 0, np.sign(q)) * (d - r) + q * r
        o.grid(mat, P, mirror=mirror, wheel=wheel)
    def lathe(o, mat, c, prof, n, wheel, side, phase=0.):
        """Turns (radius, y) points around an axle along y."""
        a = np.linspace(0, 2 * np.pi, n + 1) + phase; r, y = np.float64(prof).T; P = np.stack([c[0] + np.cos(a)[:, None] * r, np.broadcast_to(c[1] + side * y, (n + 1, len(r))), c[2] + np.sin(a)[:, None] * r], -1); o.grid(mat, P, flip=side > 0, wheel=wheel, mirror=False)

def wheel(M, c, r, width, side, steer, detail, style=0, heavy=False):
    """Tyre, rim, spokes and brake disc. c: centre of the axle at the middle of the tyre; side: +1 left. The turning parts are one cluster group, see `clusters`."""
    w = (tuple(np.float64(c)), 2 if steer else 1, r); r = r - .0015; h = width / 2; k = .60 if heavy else .70; R = r * k
    if detail >= 2:
        n = 16 if detail == 2 else 10; M.lathe("tyre", c, [(R * .2, -h * .8), (r * .97, -h * .8), (r, -h * .5), (r, h * .6), (r * .95, h), (R, h * .92)], n, w, side); M.lathe("rim", c, [(R, h * .9), (R * .3, h * .55), (0, h * .6)], n, w, side); return
    if detail == 0:
        # Recessed lug nuts, machined lip and raised sidewall bead.
        for a in np.arange(6 if heavy else 5) * (2*np.pi/(6 if heavy else 5)):
            center = (c[0]+.155*R*np.cos(a), c[1], c[2]+.155*R*np.sin(a))
            M.lathe("dark", center, [(.012,.69*h),(.011,.76*h),(0,.76*h)], 6, w, side)
        M.lathe("chrome", c, [(1.01*R,.86*h),(.998*R,.89*h),(.975*R,.84*h)], 32, w, side)
        M.lathe("tyre", c, [(.88*r,h),(.865*r,h+.003),(.85*r,h)], 32, w, side)
    n = 32 if detail == 0 else 20; e = h * .25
    M.lathe("tyre", c, [(R * .98, -h * .85), (r * .93, -h), (r * .985, -h * .82), (r, -h * .55), (r, h * .55), (r * .985, h * .82), (r * .93, h), (R * 1.04, h * .96), (R, h * .84)], n, w, side)
    M.lathe("rim", c, [(R, h * .86), (R * .955, h * .80), (R * .93, h * .55), (R * .90, -h * .1)], n, w, side); M.lathe("disc", c, [(R * .92, -h * .1), (R * .80, -h * .08), (R * .78, h * .05), (R * .30, h * .05)], n, w, side)
    m = 10 if heavy else (5, 10, 7)[style]; wide = (.16, .075, .11)[style] if not heavy else .10; seg = 4 if detail == 0 else 2; q = np.linspace(0, 1, seg + 1); rr = R * (.16 + .80 * q); dome = h * ((.62 if not heavy else .1) + .22 * q ** 2)
    for i in range(m):
        a = 2 * np.pi * i / m; hw = R * wide * (1 + .5 * (1 - q) ** 2 + .35 * q ** 4); u, v = np.float64([np.cos(a), 0, np.sin(a)]), np.float64([-np.sin(a), 0, np.cos(a)]); mid = np.float64(c) + rr[:, None] * u; Y = np.float64([0, 1, 0]) * side
        P = np.stack([mid - hw[:, None] * v + (dome - .03)[:, None] * Y, mid - hw[:, None] * v * .8 + dome[:, None] * Y, mid + hw[:, None] * v * .8 + dome[:, None] * Y, mid + hw[:, None] * v + (dome - .03)[:, None] * Y], 1); M.grid("rim", P, flip=side > 0, wheel=w, mirror=False)
    M.lathe("rim", c, [(R * .24, h * .45), (R * .22, h * .70), (R * .10, h * .74), (0, h * .74)], 12 if detail == 0 else 8, w, side)

def car(L, W, r, base, front, belt, roof, cabin, windows, low=.17, over=.055, crown=.055, crown_roof=.042, tumble=.17, corner=(.62, .44), nose=(.10, .16), tail=(.06, .10), taper=(.10, .07), style=0, face=0, kind="car", paint="paint", detail=0, plate_z=None, H=None, bed=None, post="gloss", grille=(.40, .60), lamp=(.56, .70), tail_lamp=(.72, .92), handles=True, cladding=.075, glass_rear=True):
    """belt: (x, z) of the shoulder; roof: (x, z) of the roof edge line; cabin: x of windscreen foot, windscreen top, rear window top, rear window foot; windows: x of the posts between the side windows."""
    M = Mesh(); fine = detail == 0; hw = W / 2; xf, xr = L / 2, -L / 2; axles = (xf - front, xf - front - base); ra = r + over; dens = (1., .55, .30, .16)[detail]; num = lambda n, lo=2: max(int(round(n * dens)), lo)
    wide = curve([(xr, hw * (1 - taper[1])), (xr * .55, hw * (1 - .012)), (0, hw), (xf * .45, hw * (1 - .008)), (xf, hw * (1 - taper[0]))]); hi = lambda x, f=curve(belt): at(f, x); lo = lambda x: low + .0 * x + .05 * step01((np.abs(x) - L / 2 + .7) / .7)
    side = curve([(0, .050), (.10, .020), (.16, .010), (.22, .015), (.36, .030), (.50, .027), (.62, .008), (.68, 0), (.70, .003), (.73, .017), (.80, .026), (.90, .038), (.96, .056), (1, .085)]) if kind == "car" else curve([(0, .035), (.10, .014), (.3, .006), (.55, 0), (.62, .0), (.66, .008), (.9, .012), (1, .022)]); fr = curve([(0, .075), (.10, .02), (.28, 0), (.50, .004), (.66, .03), (.80, nose[0]), (.92, nose[0] * 1.5), (1, nose[0] * 1.6 + .05)]); rr = curve([(0, .035), (.06, .016), (.12, .010), (.32, 0), (.46, .006), (.53, .042), (.70, .048 + tail[0] * .5), (.86, .045 + tail[0]), (.94, .022 + tail[0]), (1, .045 + tail[0])]) if kind == "car" else curve([(0, .06), (.1, .008), (.3, 0), (.5, .004), (1, .02)])
    B = Loft(xf, xr, wide, lo, hi, side, fr, rr, corner=corner, arches=axles, ra=ra); B.wz = r
    # ---- lower body
    S = [*np.linspace(0, 1, num(13, 4) + 1), *np.linspace(1, 2, num(16, 3) + 1), *np.linspace(2, 3, num(12, 4) + 1)]; na = (9, 6, 4, 3)[detail]
    for a in axles: S += list(B.s_of(a + (ra + 1e-4) * np.cos(np.linspace(0, np.pi, 2 * na + 1)))) + ([] if detail > 1 else list(B.s_of([a + ra + .05, a - ra - .05])))
    if bed: S += list(B.s_of([bed[0] + .012, bed[0], bed[1], bed[1] - .012]))
    S = np.unique(np.round(S, 5)); keep = np.r_[True, np.diff(S) > (.004 if not bed else .0005)]; S = S[keep]
    T = np.float64([(0, .045, .10, .16, .22, .30, .42, .54, .62, .68, .70, .73, .80, .88, .94, .98, 1), (0, .10, .16, .36, .55, .68, .73, .86, .95, 1), (0, .10, .35, .64, .9, 1), (0, .3, .66, 1)][detail]); G = B(S[:, None], t=T[None]); x = G[:, 0, 0]
    inner = G[:, 0] * [1, .58, 1]; wall = np.stack([inner[:, 0], inner[:, 1], lo(x)], -1); under = wall * [1, 0, 1]   # the arch's lining, the wall behind the wheel and the floor
    rows = np.float64([(.985, .95, .86, .72, .5, .25, 0), (.97, .85, .5, 0), (.93, .5, 0), (.5, 0)][detail]); E = G[:, -1]; cap = np.stack([np.stack([E[:, 0], E[:, 1] * k, E[:, 2] + crown * np.minimum(E[:, 1] / hw * 1.3, 1) * (1 - k ** 2.4)], -1) for k in rows], 1)
    if bed: cap[(x <= bed[0]) & (x >= bed[1])] -= np.float64([0, 0, 1])[None, None] * (np.where(rows <= .90, bed[2], 0) + 0.)[None, :, None]
    if bed and detail < 3: rail = np.where(rows <= .90)[0]
    A = np.concatenate([under[:, None], wall[:, None], inner[:, None], G, cap], 1); clad = np.searchsorted(T, cladding + .01)
    def skin(i, j):
        if j < 3 or j < 2 + clad: return "dark"
        if bed and j >= len(T) + 3 and bed[1] - .02 < x[i] <= bed[0] + .02 and x[i + 1] >= bed[1] - .02: return "dark"
        return paint
    M.grid(skin, A)
    # ---- cabin
    xw, xt, xb, xe = cabin; zr = curve(roof); foot = lambda q: hi(q) + np.where(q > 0, .0, 0.) - .012; bow = .035
    lean = (lambda t: xw + (xt - xw) * t + bow * 4 * t * (1 - t) * np.clip((xw - xt) * 2, 0, 1), lambda t: xe + (xb - xe) * t - bow * 4 * t * (1 - t) * np.clip((xb - xe) * 2, 0, 1)); g0 = lambda q: at(wide, q) - .088
    gw = curve([(min(xe, xb) - .3, hw * .87), ((xe + xt) / 2, hw - .085), (max(xw, xt) + .3, hw * .90)]) if kind == "car" else curve([(xr - 1, hw - .035), (xt, hw - .035), (xf, hw * .91)]) if kind == "van" else curve([(xr - 1, hw - .03), (xf + 1, hw - .03)])
    cs = curve([(0, 0), (.3, tumble * .22), (.6, tumble * .52), (.90, tumble * .88), (.95, tumble * .98), (1, tumble + .035)]); cf = curve([(0, 0), (.915, 0), (1, .03)]); C = Loft(xw, xe, gw, foot, lambda q: at(zr, q), cs, cf, cf, corner=dict(car=(.30, .30), van=(.30, .14), bus=(.16, .16))[kind], p=(3.4, 3.2), q=(2.4, 2.4), lean=lean)
    s0, s1, s2, s3 = .80, 1.0, 2.0, 2.22; mids = [np.interp(-p, [-(lean[0](.5) - C.corner[0]), -(lean[1](.5) + C.corner[1])], [1, 2]) for p in windows if p is not None]; pw = (.045 if kind != "bus" else .05) / abs(lean[0](.5) - lean[1](.5)) * 2
    edge = [s0, s0 + .05, s1 - .02, s1 + .04, s2 - .05, s2 + .02, s3 - .05, s3] + [m + d for m in mids for d in (-pw / 2, pw / 2)]; body_glass = windows[0] is not None or len(windows) > 1
    S2 = np.unique(np.round(np.r_[edge if detail < 3 else [s0, s1, *mids, s2, s3], np.linspace(0, s0, num(7, 2) + 1), np.linspace(s1, s2, num(9, 2) + 1), np.linspace(s3, 3, num(6, 2) + 1), [.9] if detail < 2 else [], [2.1] if detail < 2 else []], 4)); S2 = S2[np.r_[True, np.diff(S2) > .003]]
    T2 = np.float64([(0, .055, .085, .25, .42, .6, .76, .89, .915, .95, .975, 1), (0, .06, .3, .6, .89, .95, 1), (0, .07, .5, .87, 1), (0, .5, .88, 1)][detail]); tg = [(.085, .89), (.06, .89), (.07, .87), (0, .88)][detail]; tr = [(.055, .915), (.06, .89), (.07, .87), (0, .88)][detail]
    G2 = C(S2[:, None], t=T2[None], clip=False); E = G2[:, -1]; r2 = np.float64([(.975, .93, .82, .62, .36, 0), (.95, .7, 0), (.6, 0), (0,)][detail]); cap2 = np.stack([np.stack([E[:, 0], E[:, 1] * k, E[:, 2] + crown_roof * np.minimum(E[:, 1] / hw * 1.5, 1) * (1 - k ** 2.2)], -1) for k in r2], 1); A2 = np.concatenate([G2, cap2], 1); sm = (S2[1:] + S2[:-1]) / 2; blind = windows[-1] is None; first = [m for m in mids]
    def shell(i, j):
        s = sm[i]
        if j >= len(T2) - 1: return paint
        t = (T2[j] + T2[j + 1]) / 2; inside = tg[0] < t < tg[1]; ring = tr[0] < t < tr[1]
        if not ring: return paint if t > .5 or kind != "bus" else "gloss"
        if s < s0: return "glass" if inside else "gloss"
        if s < s0 + .05: return "gloss"
        if s < s1 - .02: return paint
        if s < s2 + .02 and detail < 3 or s < s2:
            if blind and first and s > first[-1] + pw / 2: return paint
            if s < s1 + .04 and detail < 3 or s > s2 - .05 and detail < 3: return "gloss"
            if any(abs(s - m) < pw / 2 for m in mids): return post
            return "glass" if inside else "gloss"
        if s < s3 - .05 or not glass_rear: return paint
        if s < s3: return "gloss" if detail < 3 else paint
        return "glass" if inside else "gloss"
    M.grid(shell, A2)
    # ---- wheels
    tw = .215 if kind == "car" else .26
    for k, a in enumerate(axles):
        for sd in (1, -1): wheel(M, (a, sd * (hw - .012 - tw / 2), r), r, tw, sd, k == 0, detail, style, heavy=kind == "bus")
    # ---- lamps, grille, gaps
    far = (.0045, .008, .02, .04)[detail]; n = (10, 5, 2, 1)[detail]; m = (3, 1, 1, 1)[detail]; ease = lambda a, b: (lambda q: a + (b - a) * q)
    zl0, zl1 = lamp; up = .035 if kind == "car" else 0.; hs = (.50, 1.0) if face != 1 else (.44, .98); M.patch(B, "gloss", hs, ease(zl0, zl0 + up * 1.6), ease(zl1 - .012, zl1 + up), n, m, far)
    f2 = far + .004
    if detail < 3:
        d = zl1 - zl0; M.patch(B, "lens", (hs[0] + .03, hs[1] - .17), ease(zl0 + .018, zl0 + .018 + up), ease(zl1 - .030, zl1 - .022 + up * .7), n, m, f2); [] if fine else M.patch(B, "head", (hs[0] + .09, hs[0] + .17), zl0 + .032, zl1 - .036, max(n // 3, 1), m, f2 + .004); [] if fine else M.patch(B, "head", (hs[0] + .24, hs[0] + .32), zl0 + .038, zl1 - .032, max(n // 3, 1), m, f2 + .004); M.patch(B, "left", (hs[1] - .17, hs[1] - .03), ease(zl0 + .028, zl0 + .046), ease(zl0 + .052, zl0 + .068), max(n // 2, 1), m, f2)
    else: M.patch(B, "head", (hs[0] + .05, hs[0] + .33), zl0 + .02, zl1 - .02, 1, 1, f2)
    if kind == "car" or kind == "van":
        body, far, f2 = far, far + .009, f2 + .009; gs = (.40, .46, .30)[face]; M.patch(B, "gloss", (0, gs), grille[0], ease(grille[1], grille[1] - .015), n + 6, m + 2, far)
        if detail < 2:
            for q in np.linspace(grille[0] + .025, grille[1] - .025, (5, 4, 6)[face] if fine else 2): M.patch(B, "chrome" if face != 2 else "dark", (0, gs - .03), q - .003, q + .003, n + 6, 1, f2)
            if fine: M.patch(B, "chrome", (0, gs), grille[1] - .002, ease(grille[1] + .010, grille[1] - .006), n, 1, f2); M.patch(B, "chrome", (0, .022), (grille[0] + grille[1]) / 2 - .028, (grille[0] + grille[1]) / 2 + .028, 2, 2, f2 + .006)
        M.patch(B, "dark", (0, .62), low + .10, ease(grille[0] - .055, grille[0] - .085), n, m, far)
        far, f2 = body, body + .004
        if detail < 2: M.patch(B, "gloss", (.68, .90), low + .13, grille[0] - .07, max(n // 2, 1), m, far); M.patch(B, "lens", (.73, .83), low + .16, low + .215, 2, 1, f2)
    a0, a1 = tail_lamp; ts = (2.02, 2.60) if kind == "car" else (2.35, 2.62); M.patch(B, "gloss", ts, ease(a0 + .02, a0), ease(a1, a1 - .02), n, m, far); M.patch(B, "tail", (ts[0] + .014, ts[1] - .012), ease(a0 + .031, a0 + .011), ease(a1 - .011, a1 - .031), n, m, f2)
    if detail < 3: c = (a0 + a1) / 2; M.patch(B, "left", (ts[0] + .22 * (ts[1] - ts[0]) / .58, ts[0] + .40 * (ts[1] - ts[0]) / .58), c - .028, c + .004, max(n // 2, 1), 1, f2 + .003); M.patch(B, "back", (ts[1] - .16 * (ts[1] - ts[0]) / .58, ts[1] - .04 * (ts[1] - ts[0]) / .58), c - .028, c + .004, max(n // 2, 1), 1, f2 + .003)
    if detail < 2: M.patch(B, "dark", (2.30, 3), low + .07, low + .17, n + 4, m, far)
    if detail < 3: k = np.linspace(0, .5, 60); q = float(np.interp(.25, B.outline(k)[1], k)); v = float(np.interp(.25, B.outline(3 - k)[1], k)); zp = a0 - .15 if kind == "car" else low + .30; M.patch(B, "plate", (0, q), low + .145, low + .255, 3, 1, .026 + far); M.patch(B, "plate", (3 - v, 3), zp, zp + .11, 3, 1, .012 + far)
    if detail < 2:
        ln = lambda *p, **k: M.line(B, p, n=20 if fine else 8, width=.008 if fine else .011, out=.0045 if fine else .011, **k); so = lambda q: float(B.s_of(q)); zt = lambda q: float(hi(q)) - .035; zs = low + .10
        if kind in ("car", "van"):
            d0 = axles[0] - ra - .10; bp = windows[0] if windows[0] is not None else (d0 - 1.05); rear_door = len([w for w in windows if w is not None]) > 1 or kind == "car" and base > 2.65 and not bed
            ln((so(d0 + .03), zs), (so(d0), .55 * zt(d0)), (so(d0 + .02), zt(d0))); ln((so(bp), zs), (so(bp), zt(bp)))
            if rear_door or kind == "van" and L > 3: e1 = axles[1] + ra * .82; ln((so(e1 + .20), zs), (so(e1 + .16), .42), (so(e1 - .02), .70), (so(e1 - .10), zt(e1)))
            ln((so(d0 + .03), zs), (so(bp), zs))
            if handles:
                for q in [bp + .20] + ([axles[1] + ra * .82 + .10] if rear_door else []): p = B(so(q), z=zt(q) - .085); M.box("paint" if paint == "paint" else paint, p + [0, .014, 0], (.20, .026, .030), .012, mirror=True); M.patch(B, "dark", (so(q + .05), so(q - .05)), zt(q) - .108, zt(q) - .095, 2, 1, far * .6)
            # bonnet and boot
            ys = np.linspace(xw - .02 if kind == "car" else xw, xf - .16, 9 if fine else 4); e = lambda k: np.float64([[q, (at(wide, q) - .085) * k, float(hi(q)) + crown * min((at(wide, q) - .085) / hw * 1.3, 1) * (1 - k ** 2.4) + .003] for q in ys]); M.grid("dark", np.stack([e(.945), e(.937)], 1), flip=False)
            M.line(B, ((0, zl1 + .055), (.5, zl1 + .045)), n=6 if fine else 3); M.line(B, ((2.62, a0 - .01), (3, a0 - .01)), n=5 if fine else 3) if kind == "car" else M.line(B, ((2.997, low + .3), (2.997, zt(xr))), n=4)
        if kind == "car" and not bed: M.line(C, ((s0 + .06, .07), (s2, .07), (s3 - .05, .07)), width=.013, out=.009, n=24 if fine else 10, mat="chrome", z=False)
        if kind == "car" and glass_rear: M.patch(C, "tail", (2.93, 3), .93, .955, 1, 1, .01, z=False)
    if detail < 2:
        # Separate rear panel, inset handle and corner reflectors.
        if kind == "van":
            M.line(C, ((2.998,.01),(2.998,.94)), width=.013, out=.007, z=False)
            M.line(C, ((2.42,.04),(2.42,.88),(2.53,.94),(3.,.94)), width=.012, out=.008, n=14, z=False)
            M.patch(B,"gloss",(2.85,2.96),.78,.85,4,1,.018)
            M.patch(B,"chrome",(2.86,2.95),.815,.839,4,1,.022)
            M.patch(B,"dark",(1.13,1.91),low+.18,low+.24,10,1,.012)
        if kind == "car":
            M.line(B, ((2.63,a0-.01),(2.67,a0-.20),(2.73,low+.25),(3.,low+.25)), width=.009, out=.009)
            M.patch(B,"gloss",(2.87,3.),a0-.039,a0-.008,4,1,.021)
            M.patch(B,"chrome",(2.88,3.),a0-.024,a0-.012,4,1,.024)
            M.patch(B,"reflector",(2.39,2.56),low+.115,low+.149,4,1,far+.009)
            M.patch(B,"dark",(.05,.49),low+.097,low+.148,6,1,far+.009)
        if fine:
            # Projector bezels and a narrow upper running light.
            M.patch(B,"head",(hs[0]+.04,hs[1]-.16),ease(zl1-.029,zl1-.016+up*.55),ease(zl1-.018,zl1-.005+up*.55),9,1,f2+.006)
            for a in (hs[0]+.13,hs[0]+.28):
                z = (zl0+zl1)*.5
                radius = min(.036,(zl1-zl0)*.24)
                angle = np.linspace(0,2*np.pi,17)[:,None]
                for mat,inner,outer,depth in (("chrome",.90,1.,.007),("gloss",.72,.90,.008),("head",0.,.72,.009)):
                    ring = np.array([outer,inner])[None,:]
                    points = B(a+.041*ring*np.cos(angle),z=z+radius*ring*np.sin(angle),out=f2+depth)
                    M.grid(mat,points)
    # ---- mirrors, wipers
    mx = xw - .30 if kind != "bus" else xf - .10; mz = float(hi(mx)) + (.085 if kind != "bus" else 1.0); top = W / 2 + .172
    if detail < 3:
        M.box(paint if kind != "bus" else "dark", (mx, top - .105, mz), (.13, .21, .135) if kind != "bus" else (.10, .21, .34), .045 if detail < 2 else 0, mirror=True, n=2 if fine else 1); M.box("gloss", (mx - .064, top - .105, mz), (.008, .17, .10), mirror=True)
        if detail < 2: M.box("dark", (mx + .01, top - .26, mz - .055), (.07, .22, .035), .012, mirror=True)
        if fine and kind != "bus":
            for y0, y1 in ((.05, .55), (-.60, -.08)):
                q = np.linspace(0, 1, 5); P = []
                for v in q: y = y0 + (y1 - y0) * v; ss = float(np.interp(abs(y), C.outline(np.linspace(0, 1, 60))[1], np.linspace(0, 1, 60))); p = C(ss, t=.10 + .03 * v, out=.008, clip=False); P.append([[p[0], y, p[2]], [p[0] - .008, y, p[2] + .014]])
                M.grid("dark", np.float64(P), mirror=False); M.grid("dark", np.float64(P), flip=True, mirror=False)
    return M, B, C, hi

SEDAN = dict(L=4.65, W=1.84, r=.33, base=2.75, front=.90, belt=[(-2.33, .93), (-2.2, .985), (-1.6, 1.0), (-.6, .955), (.6, .925), (1.0, .915), (1.6, .84), (2.1, .74), (2.33, .66)], roof=[(-2.3, 1.10), (-1.0, 1.375), (-.4, 1.40), (.1, 1.395), (.5, 1.33), (1.3, 1.0)], cabin=(1.12, .18, -.88, -1.62), windows=(-.28,), tail_lamp=(.70, .88))
CARS = dict(
    sedan=dict(SEDAN),
    coupe=dict(L=4.45, W=1.86, r=.34, base=2.6, front=.90, belt=[(-2.23, .88), (-2.1, .94), (-1.6, .95), (-.6, .90), (.6, .86), (1.0, .85), (1.6, .78), (2.0, .68), (2.23, .59)], roof=[(-2.2, 1.0), (-1.1, 1.22), (-.45, 1.29), (.0, 1.29), (.4, 1.23), (1.2, .92)], cabin=(1.05, .02, -.85, -1.85), windows=(-.55,), low=.14, tumble=.20, style=1, face=1, lamp=(.52, .63), grille=(.34, .52), tail_lamp=(.70, .83), corner=(.70, .60), crown=.08),
    hatch=dict(L=4.0, W=1.76, r=.32, base=2.55, front=.78, belt=[(-2.0, .93), (-1.8, .985), (-1.0, .97), (.4, .92), (.9, .915), (1.4, .85), (1.8, .75), (2.0, .66)], roof=[(-2.0, 1.36), (-1.5, 1.415), (-.8, 1.445), (0, 1.445), (.35, 1.40), (1.1, 1.0)], cabin=(1.06, .12, -1.42, -1.86), windows=(-.32,), style=2, face=2, tail_lamp=(.74, .95), corner=(.60, .42), grille=(.44, .56)),
    wagon=dict(L=4.75, W=1.84, r=.33, base=2.8, front=.90, belt=[(-2.38, .95), (-2.2, 1.0), (-1.6, 1.0), (-.6, .955), (.6, .925), (1.05, .915), (1.65, .84), (2.15, .74), (2.38, .66)], roof=[(-2.38, 1.36), (-1.9, 1.42), (-.9, 1.445), (0, 1.445), (.45, 1.37), (1.3, 1.0)], cabin=(1.16, .18, -1.72, -2.22), windows=(-.30, -1.22), style=1, tail_lamp=(.72, .94), corner=(.62, .44)),
    suv=dict(L=4.7, W=1.93, r=.38, base=2.75, front=.90, belt=[(-2.35, 1.10), (-2.2, 1.15), (-1.4, 1.15), (.6, 1.10), (1.0, 1.09), (1.7, 1.03), (2.15, .94), (2.35, .84)], roof=[(-2.35, 1.60), (-1.9, 1.655), (-.8, 1.685), (0, 1.685), (.35, 1.63), (1.1, 1.18)], cabin=(1.08, .20, -1.68, -2.18), windows=(-.36, -1.26), low=.25, cladding=.14, face=1, lamp=(.72, .86), grille=(.52, .78), tail_lamp=(.88, 1.09), corner=(.55, .42), over=.065, style=2),
    mini=dict(L=3.6, W=1.66, r=.30, base=2.35, front=.66, belt=[(-1.8, .93), (-1.65, .97), (-.8, .955), (.5, .92), (.85, .92), (1.3, .86), (1.62, .76), (1.8, .66)], roof=[(-1.8, 1.39), (-1.4, 1.45), (-.6, 1.485), (.05, 1.48), (.4, 1.42), (1.1, 1.0)], cabin=(1.08, .22, -1.36, -1.68), windows=(-.22,), style=1, face=2, tail_lamp=(.72, .95), corner=(.55, .40), grille=(.42, .52), lamp=(.55, .72)),
    pickup=dict(L=5.35, W=1.94, r=.40, base=3.2, front=.95, belt=[(-2.68, 1.10), (-2.5, 1.13), (-.8, 1.13), (.6, 1.11), (1.1, 1.11), (1.8, 1.07), (2.4, .99), (2.68, .88)], roof=[(-.9, 1.68), (-.5, 1.73), (.1, 1.745), (.45, 1.70), (1.2, 1.2)], cabin=(1.22, .42, -.60, -.74), windows=(.12,), low=.30, cladding=.12, face=1, lamp=(.76, .92), grille=(.54, .86), tail_lamp=(.80, 1.06), corner=(.48, .20), bed=(-.86, -2.56, .44), over=.07, style=2, crown=.05),
    van=dict(L=5.3, W=2.0, r=.35, base=3.2, front=.86, belt=[(-2.65, 1.12), (-1, 1.12), (1.2, 1.12), (1.8, 1.08), (2.3, .96), (2.65, .78)], roof=[(-2.65, 1.985), (-2.3, 2.02), (.6, 2.03), (1.1, 1.98), (1.6, 1.6), (2.2, 1.0)], cabin=(2.02, 1.10, -2.57, -2.625), windows=(.42, None), low=.21, tumble=.10, kind="van", paint="fixed", lamp=(.66, .84), grille=(.42, .60), tail_lamp=(.72, 1.05), corner=(.50, .16), nose=(.08, .1), taper=(.09, .015), handles=True, glass_rear=False, crown=.04, crown_roof=.045),
    minibus=dict(L=5.4, W=2.0, r=.35, base=3.2, front=.86, belt=[(-2.7, 1.12), (-1, 1.12), (1.25, 1.12), (1.85, 1.08), (2.35, .96), (2.7, .78)], roof=[(-2.7, 2.02), (-2.3, 2.06), (.6, 2.07), (1.15, 2.02), (1.7, 1.6), (2.3, 1.0)], cabin=(2.07, 1.15, -2.61, -2.675), windows=(.50, -.55, -1.60), low=.21, tumble=.10, kind="van", lamp=(.66, .84), grille=(.42, .60), tail_lamp=(.72, 1.05), corner=(.50, .18), nose=(.08, .1), taper=(.09, .015), style=1, crown=.04, crown_roof=.045),
    bus=dict(L=11.6, W=2.5, r=.48, base=5.9, front=2.7, belt=[(-5.8, 1.10), (5.8, 1.10)], roof=[(-5.8, 2.97), (5.8, 2.97)], cabin=(5.77, 5.66, -5.72, -5.77), windows=(4.35, 3.05, 1.75, .45, -.85, -2.15, -3.45, -4.70), low=.27, tumble=.045, kind="bus", paint="fixed", lamp=(.58, .78), tail_lamp=(.70, 1.02), corner=(.28, .20), nose=(.012, .02), tail=(.0, .0), taper=(.01, .01), crown=.0, crown_roof=.10, cladding=.12))
CARS["taxi"] = dict(CARS["sedan"], paint="fixed", style=2)
COLOUR = dict(taxi=(.74, .43, .02), van=(.72, .72, .70), bus=(.55, .05, .04), truck=(.20, .30, .42), school=(.80, .42, .02), box=(.74, .75, .76)); CLASS = dict(truck=15, bus=16, school=16, box=15); ORDER = ["sedan", "coupe", "hatch", "wagon", "suv", "mini", "taxi", "pickup", "van", "minibus", "bus", "truck",
         "crossover", "esuv", "bigsuv", "offroad", "compact", "hothatch", "fastback", "saloon", "classic",
         "boxy", "mpv", "panel", "kei", "minitruck", "school", "box", "commuter", "supermini", "softroader"]   # those of the second and third line only exist as models
SIZE = dict(  # low corner and extent of the box around each, mirrors included; the engine takes the size of its cars from there
    sedan=((-2.349, -1.095, 0.001), (4.696, 2.19, 1.4638)),
    coupe=((-2.249, -1.105, 0.001), (4.496, 2.21, 1.3535)),
    hatch=((-2.024, -1.055, 0.0009), (4.046, 2.11, 1.5092)),
    wagon=((-2.399, -1.095, 0.001), (4.796, 2.19, 1.5097)),
    suv=((-2.374, -1.14, 0.0011), (4.746, 2.28, 1.7491)),
    mini=((-1.824, -1.005, 0.0009), (3.646, 2.01, 1.5482)),
    taxi=((-2.349, -1.095, 0.001), (4.696, 2.19, 1.584)),
    pickup=((-2.699, -1.145, 0.0012), (5.396, 2.29, 1.806)),
    van=((-2.674, -1.175, 0.001), (5.346, 2.35, 2.091)),
    minibus=((-2.724, -1.175, 0.001), (5.446, 2.35, 2.131)),
    bus=((-5.824, -1.425, 0.0014), (11.646, 2.85, 3.0906)),
    truck=((-3.824, -1.275, 0.0013), (7.646, 2.55, 3.1987)))

SEATS = dict(  # what seats() says, for the kinds that only exist as models
    crossover=(-0.1, 1.36, 2., .81), esuv=(-0.1, 1.36, 2., .84), bigsuv=(-0.05, 1.48, 3., .86), offroad=(-0.2, 1.51, 2., .86), compact=(-0.23, 1.20, 2., .77),
    hothatch=(-0.38, 1.14, 2., .79), fastback=(-0.07, 1.17, 2., .82), saloon=(-0.07, 1.22, 2., .81), classic=(-0.22, 1.22, 2., .78), boxy=(-0.12, 1.44, 3., .70),
    mpv=(0.02, 1.30, 3., .85), panel=(-0.28, 1.44, 1., .86), kei=(0.12, 1.53, 2., .73), minitruck=(0.92, 1.60, 1., .78), school=(1.0, 2.05, 6., 1.08), box=(1.25, 1.58, 1., .88), commuter=(-0.05, 1.20, 2., .80), supermini=(-0.15, 1.24, 2., .77), softroader=(-0.1, 1.38, 2., .83))
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
WHEELS, STYLE, HEAVY = ("sedan", "wagon", "pickup", "crossover", "esuv", "bigsuv", "saloon"), dict(sedan=1, hatch=2, coupe=1, minibus=2, fastback=1, hothatch=1, compact=2, mpv=2, offroad=1), ("bus", "truck", "school", "box")   # those that take the wheels of the modelled SUV; spokes of the others
BOUNDS = {}
def fit(M, name, detail):
    """Stretches the body, by a percent or so, to fill its box exactly. All levels are stretched like the finest one."""
    if name not in BOUNDS:
        if detail: build(name, 0)
        else: P = np.concatenate([p[1] for p in M.parts]); BOUNDS[name] = P.min(0), P.max(0)
    size = SIZE[name]; lo, hi = map(np.copy, BOUNDS[name]); a = np.float64(size[0]); e = np.float64(size[1]); a[2] = lo[2] = 0; k = e / (hi - lo); f = lambda P: np.clip(a + (P - lo) * k, a, a + e); M.parts = [(m, f(P) if w is None else P, F, w) for m, P, F, w in M.parts]; return M
def seats(name):
    """For the glass: where the first row's backs stand, how high the seats are, how many rows, half the width inside. See cabin() in shade.comp."""
    if name == "truck": return 2.93, 1.66, 1., 1.0
    if name not in CARS: return SEATS[name]
    c = CARS[name]; return c["cabin"][1] - (.35 if name != "bus" else 1.1), float(at(curve(c["belt"]), 0.)) + (.24 if name != "bus" else .42), dict(pickup=1., van=1., minibus=3., bus=11.).get(name, 2.), c["W"] / 2 - .12
def truck(detail):
    """A cab in front of a box body."""
    k = dict(L=2.25, W=2.2, r=.45, base=9., front=1.13, belt=[(-1.13, 1.36), (.6, 1.36), (1.0, 1.28), (1.13, 1.18)], roof=[(-1.13, 2.36), (0, 2.38), (.6, 2.34), (1.1, 2.2)], cabin=(1.08, .62, -1.04, -1.08), windows=(-.72, None), low=.42, tumble=.07, kind="van", paint="fixed", lamp=(.80, .96), grille=(.74, 1.02), tail_lamp=(.8, 1.), corner=(.34, .10), nose=(.02, .05), taper=(.02, .0), glass_rear=False, crown=.0, crown_roof=.04, handles=False, detail=detail)
    M, B, C, hi = car(**k); dx = 3.8 - 1.125; out = Mesh()
    for m, P, F, w in M.parts:
        if w is not None and w[0][0] < -2 or m in ("tail", "back") or m == "plate" and P[:, 0].mean() < 0: continue
        if m == "left" and P[:, 0].mean() < 0 or m == "right" and P[:, 0].mean() < 0: continue
        out.parts.append((m, P + [dx, 0, 0], F, None if w is None else ((w[0][0] + dx, *w[0][1:]), *w[1:])))
    d = detail; b = lambda *a, **q: out.box(*a, **q); b("white", (-1.12, 0, 2.06), (5.3, 2.36, 2.28), .035 if d < 2 else 0); b("dark", (-.95, 0, .80), (5.6, .9, .22)); b("dark", (-3.74, 0, .60), (.08, 2.1, .13))
    if d < 2:
        for x in np.linspace(-3.7, 1.46, 9 if d == 0 else 5): b("chrome", (x, 1.183, 2.06), (.045, .012, 2.2), mirror=True)
        b("chrome", (-1.12, 1.18, .95), (5.3, .03, .07), mirror=True); b("dark", (-1.0, .98, .62), (2.0, .06, .34), .02, mirror=True); b("chrome", (-3.776, .02, 2.06), (.012, .03, 2.1)); b("chrome", (-3.776, .45, 2.0), (.02, .025, 1.9), mirror=True)
    for sd in (1, -1): wheel(out, (-1.53, sd * .95, .45), .45, .30, sd, False, d, heavy=True); b("dark", (-1.53, sd * .95, .945), (1.05, .34, .03)); b("dark", (-2.05, sd * .95, .66), (.02, .34, .5))
    if d < 3: b("tail", (-3.79, .86, .60), (.03, .20, .09), mirror=True); b("left", (-3.79, .70, .60), (.03, .09, .09), mirror=True); b("back", (-3.79, .60, .60), (.03, .08, .09), mirror=True); b("plate", (-3.79, 0, .60), (.03, .50, .11))
    return out
def build(name, detail):
    M, B = (truck(detail), None) if name == "truck" else car(**CARS[name], detail=detail)[:2]; d = detail
    if name == "taxi":
        M.box("white", (-.2, 0, 1.50), (.22, .66, .12), .03 if d < 2 else 0); M.box("gloss", (-.2, 0, 1.45), (.30, .72, .02))
    if name == "bus":
        M.box("gloss", (5.775, 0, 2.86), (.03, 1.7, .26)); M.box("white", (5.795, 0, 2.86), (.008, 1.3, .15)) if d < 3 else 0
        if d < 2:
            for x in (4.75, .75): a, b = B.s_of([x + .58, x - .58]); M.patch(B, "gloss", (a, b), .33, 1.08, 3, 4, .006, right=True); [M.box("dark", (x + d, -1.236, 1.62), (.03, .03, 2.5)) for d in (-.58, 0, .58)]
            M.box("white", (0, 0, 3.05), (3.0, 1.5, .06), .02); M.box("white", (-3.6, 0, 3.05), (2.0, 1.5, .06), .02)
    return fit(M, name, detail)

# ---------- normals, clusters, levels ----------
def oct8(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9); o = n[:, :2].copy(); m = n[:, 2] < 0; o[m] = (1 - np.abs(n[m][:, 1::-1])) * np.where(n[m][:, :2] >= 0, 1, -1); return np.round(np.clip(o, -1, 1) * 127).astype(np.int8)
def oct16(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9); o = n[:, :2].copy(); m = n[:, 2] < 0; o[m] = (1 - np.abs(n[m][:, 1::-1])) * np.where(n[m][:, :2] >= 0, 1, -1); return np.round(np.clip(o, -1, 1) * 32767).astype(np.int16)
def normals(P, F, crease=38.):
    """Welds equal places; a corner's normal is the mean of the faces around it that turn less than `crease` degrees away from its own."""
    _, inv = np.unique(np.round(P, 5), axis=0, return_inverse=True); W = inv.reshape(-1)[F]; T = P[F]; fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); un = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-15); cos = np.cos(np.radians(crease)); c = W.ravel(); face = np.repeat(np.arange(len(F)), 3); order = np.argsort(c, kind="stable"); c2, f2 = c[order], face[order]; start = np.r_[0, np.where(np.diff(c2))[0] + 1, len(c2)]; N = np.zeros((len(c), 3))
    for a, b in zip(start[:-1], start[1:]): fs = f2[a:b]; ok = un[fs] @ un[fs].T > cos; N[order[a:b]] = ok @ fn[fs]
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15; return N.reshape(-1, 3, 3)
def level(M):
    """[(material, wheel, P, N, F)], normals taken over all materials of the body together."""
    out = []
    for w in dict.fromkeys(p[3] for p in M.parts):
        ps = [p for p in M.parts if p[3] == w]; off = np.cumsum([0] + [len(p[1]) for p in ps]); P = np.concatenate([p[1] for p in ps]); F = np.concatenate([p[2] + o for p, o in zip(ps, off)]); mat = np.concatenate([[p[0]] * len(p[2]) for p in ps]); N = normals(P, F)
        for m in dict.fromkeys(mat): k = mat == m; V = np.c_[np.round(P[F[k]].reshape(-1, 3), 5), np.round(N[k].reshape(-1, 3), 3)]; U, inv = np.unique(V, axis=0, return_inverse=True); f = inv.reshape(-1, 3); first = np.zeros(len(U), int); first[inv.reshape(-1)] = np.arange(len(V)); out.append((m, w, U[:, :3], N[k].reshape(-1, 3)[first], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]))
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
def modelled(name, d):
    """A car made by hand instead, from tools/models (see tools/car_suv.py): its body, and one wheel put in the four places."""
    z = np.load(f"{MODELS}/{name}.npz"); M = Mesh(); put = lambda P, F, m, w: [M.add(str(k), P, F[m == k], w) for k in np.unique(m)]; full = z["P0"]; e = np.ptp(full, axis=0); low, e = map(np.float64, SIZE.get(name, (-e / 2, e))); mid = (full.max(0) + full.min(0)) / 2; k = np.minimum(1, e / np.ptp(full, axis=0)); k[2] = 1; mid[2] = 0; mid[1] = 0
    body = (z[f"P{d}"] - mid) * k + (low + e / 2) * [1, 1, 0]; body[:, :2] = np.clip(body[:, :2], low[:2], (low + e)[:2]); put(body, z[f"F{d}"], z[f"M{d}"], None); hubs = np.float64(z["hubs"]); hubs[:, 0] = (hubs[:, 0] - mid[0]) * k[0] + low[0] + e[0] / 2   # never outside the box the engine drives
    rims = np.load(f"{MODELS}/suv.npz") if name in WHEELS and os.path.exists(f"{MODELS}/suv.npz") else z if "p0" in z else None; tw = .30 if name in HEAVY else .22
    if d < 3 and not (z[f"M{d}"] == "well").any() and rims is z:                                # a body without wheel wells: one could look through it above the wheel
        out = float(z["p0"][:, 1].max())
        for h in hubs:
            R, a = h[2] + .065, np.linspace(-.25, np.pi + .25, (25, 15, 9)[d]); n = len(a); ring = lambda y: np.stack([h[0] + R * np.cos(a), np.full(n, y), h[2] + R * np.sin(a)], 1); y = h[1] + out
            v = np.r_[ring(y - .42), ring(y - .035), [[h[0], y - .42, h[2]]]]; f = np.array([t for i in range(n - 1) for t in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i), (2 * n, i + 1, i))]); M.add("well", v, f, None); M.add("well", v * [1, -1, 1], f[:, ::-1], None)
    for i, h in enumerate(hubs):
        for sd in (1, -1):
            if rims is None: wheel(M, (h[0], sd * (h[1] - .012 - tw / 2), h[2]), h[2], tw, sd, i == 0, d, STYLE.get(name, 0), heavy=name in HEAVY); continue
            k = 1. if rims is z else h[2] / float(rims["hubs"][0][2]); p = rims[f"p{d}"] * k; y = h[1] if rims is z else h[1] - float(rims["p0"][:, 1].max()) * k; c = h[0], y * sd, h[2]; F = rims[f"f{d}"]; put(p * [1, sd, 1] + c, F if sd > 0 else F[:, ::-1], rims[f"m{d}"], (c, 2 if i == 0 else 1, h[2]))
    return M
def work(name):
    """All levels of a car: [(error, [(material, wheel, P, N, clusters)])]."""
    L = [level(modelled(name, d) if os.path.exists(f"{MODELS}/{name}.npz") else build(name, d)) for d in range(4)]; full = samples(L[0], .02); err = 0.; out = []
    for d, q in enumerate(L):
        if d: err = max(float(np.quantile(cKDTree(samples(q, .012)).query(full)[0], .98)), err * 1.6, (0, .006, .025, .07)[d])
        out.append((err, [(m, w, P, N, clusters(P, F)) for m, w, P, N, F in q]))
    return out
def write(path, order=ORDER, work=work):
    """Header 'LSCR', sizes in bytes, then materials, meshes and meshlets in the layout of the pack, vertices of 12 (the last 4 are the normal once more, finer) and triangles of 3 bytes (see Pack::new_cars)."""
    names, mats, meshes, lets, vb, tb = {}, [], [], [], [], []; nv = nt = 0
    def mat(m, car):
        key = (m, CLASS.get(car, 14), COLOUR[car] if m == "fixed" else None)
        if key not in names: c, rough, metal, fl, emit, lamp = MATS[m]; names[key] = len(mats); mats.append(struct.pack("4f4f4I2IfI", *(key[2] or c), 0., rough, metal, 1., 1., *(0xffffffff,) * 4, key[1], fl | 1024, emit, lamp))
        return names[key]
    with Pool(min(6, cpu_count())) as pool: made = pool.map(work, order, 1)
    for name, L in zip(order, made):
        lo = np.min([p.min(0) for _, q in L for _, _, p, _, _ in q], 0); hi = np.max([p.max(0) for _, q in L for _, _, p, _, _ in q], 0); (a, e) = SIZE.get(name, (lo, hi - lo)); glass = seats(name); a, e = np.float64(a), np.float64(e)
        if (lo < a - 1e-4).any() or (hi > a + e + 1e-4).any(): print("  OUTSIDE", name, lo - a, a + e - hi)
        a, e = np.minimum(lo, a), np.maximum(hi, a + e) - np.minimum(lo, a); table = []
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

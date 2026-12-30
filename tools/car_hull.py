"""Trucks, buses and other box-shaped vehicles for tools/car_loft.py, put together from hulls: upright shells with rounded corners, a raked front and wheel openings cut from below.
Like the cars they are types of vehicle and nobody's product: no make, no badge, no lettering. Metres; x across, y forward from the middle, z up."""
from math import cos, sin, pi, sqrt
from mathutils.bvhtree import BVHTree
import numpy as np
from car_loft import Skin, lamp, plate, box, seq, mix, line, curve

class Hull(Skin):
    """Several shells. The things that lie on the skin (sheets, seams, lamps) go on the one drawn last."""
    def __init__(self, **c): super().__init__(dict(style=dict(rim=c.pop("rim", "heavy"), front="", paint=c.pop("paint", "paint")), **c)); self.whole = self.c.tail, self.c.nose
    def body(self, y0, y1, w, z0, z1, mat=None, axles=(), rf=.16, rr=.08, rt=.08, front=((0, 0),), rear=((0, 0),), lean=0., belt=1.2, bulge=.05, crown=.02, gap=.045, floor=True, low=None):
        """A shell from y0 to y1, half as wide as 2 w, between the heights z0 and z1. front, rear: how far the ends draw back at each height; lean: how much narrower it is at the top; low: the height of its lower edge along y."""
        c = self.c; c.tail, c.nose, c.floor = y0, y1, z0; self.paths = {}; self.shape = w, z0, z1, rf, rr, front, rear, lean, belt, bulge; R = c.r + gap; Y = []; bottom = (lambda y: curve(y, low)) if low else lambda y: z0
        a = y0 + rr + max(d for _, d in rear) + .01; b = y1 - rf - max(d for _, d in front) - bulge - .01
        for ax in sorted(axles):
            e = ax - R - .03; Y += [(y, bottom(y)) for y in seq(a, e, max(1, round((e - a) / .5)))[:-1]] + [(ax - R - .012, bottom(e))]
            Y += [(ax + R * sin(t), max(bottom(ax), c.r + R * cos(t))) for t in seq(-pi / 2, pi / 2, 22)] + [(ax + R + .012, bottom(ax + R))]; a = ax + R + .03
        Y += [(y, bottom(y)) for y in seq(a, b, max(1, round((b - a) / .5)))]; Y = sorted(Y + [q for q in low or () if a < q[0] < b]) if low else Y; self.Y = [y for y, _ in Y]; n = len(self.half(z0)); Z0 = [bottom(y0)] * ((n - len(Y)) // 2) + [z for _, z in Y]; Z0 += [bottom(y1)] * (n - len(Z0)); rows = [0, .04, .12, .22, .32, .42, .52, .62, .72, .82, .91, 1]; V = []; top = z1 - rt
        for t in rows: V.append([(*self.half(mix(z, top, t))[i], mix(z, top, t)) for i, z in enumerate(Z0)])
        for a in seq(0, pi / 2, 5)[1:]: d = rt * (1 - cos(a)); z = top + rt * sin(a); V.append([(x, y, z) for x, y in self.half(z, d)])
        m = len(V); v = [p for r in V for p in r]; F = [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(m - 1) for i in range(n - 1)]; mid = (0, (y0 + y1) / 2, (z0 + z1) / 2); mat = mat or c.style["paint"]
        W = v + [(-x, y, z) for x, y, z in v]; G = F + [tuple(i + len(v) for i in f[::-1]) for f in F]; last = V[-1]; q = 6; r = [(x * (1 - 2 * i / q), y, z + crown * (1 - (1 - 2 * i / q) ** 2)) for x, y, z in last for i in range(q + 1)]; H = [(i * (q + 1) + j, i * (q + 1) + j + 1, i * (q + 1) + q + j + 2, i * (q + 1) + q + j + 1) for i in range(n - 1) for j in range(q)]
        self.add(v, F, mat, core=mid); self.add([(-x, y, z) for x, y, z in v], [f[::-1] for f in F], mat, core=mid); self.add(r, H, mat, core=(0, mid[1], z0)); self.tree = BVHTree.FromPolygons(W + r, G + [tuple(i + len(W) for i in f) for f in H])
        if floor:
            k = (n - len(Y)) // 2; low = [(V[0][i][0] - .02, *V[0][i][1:]) for i in range(n)]
            for s in (-1, 1): self.add([(s * x, y, z) for x, y, z in low] + [(s * max(x - .42, 0), y, z) for x, y, z in low], [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], "well", core=(0, mid[1], 9.))
            i = [z0 + .02] * 4; self.add([(-w + .4, y0 + .1, i[0]), (w - .4, y0 + .1, i[0]), (w - .4, y1 - .1, i[0]), (-w + .4, y1 - .1, i[0])], [(0, 1, 2, 3)], "dark", core=(0, mid[1], 9.))
        return self
    def half(self, z, d=0.):
        """The right half of the outline at a height, from the middle of the rear round to the middle of the front."""
        w, z0, z1, rf, rr, front, rear, lean, belt, bulge = self.shape; c = self.c; at = lambda q: curve(z, q) if len(q) > 1 else q[0][1]; W = w - lean * max(0, (z - belt) / (z1 - belt)) - d; a = c.tail + at(rear) + d; b = c.nose - at(front) - d; r, f = max(rr - d, .004), max(rf - d, .004); bow = lambda x: bulge * (x / w) ** 2; e = b - bow(W - f)
        return [(x, a) for x in seq(0, W - r, 5)] + [(W - r + r * sin(t), a + r - r * cos(t)) for t in seq(0, pi / 2, 7)[1:]] + [(W, y) for y in self.Y] + [(W - f + f * cos(t), e - f + f * sin(t)) for t in seq(0, pi / 2, 9)] + [(x, b - bow(x)) for x in seq(W - f, 0, 7)[1:]]
    def line(self, e, z):
        k = e, round(z, 3)
        if k not in self.paths: q = np.float64(self.half(z)); q = q[::-1] if e > 0 else q; self.paths[k] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))], q
        return self.paths[k]
    def round(self, e, s):
        """(p, z) on an end: p metres from its middle along the skin, on round the corner to the side."""
        def at(p, z, d): l, q = self.line(e, z); return self.snap((float(np.interp(abs(p), l, q[:, 0])) * s * (1 if p >= 0 else -1), float(np.interp(abs(p), l, q[:, 1])), z), d)
        return at
    def flat(self, s):
        def at(y, z, d): q = np.float64(self.half(z)); return self.snap((s * float(np.interp(y, q[5:-6, 1], q[5:-6, 0])), y, z), d)
        return at
def pane(k, at, a, b, lo, hi, r=.05, edge=.022, nu=10, nv=4, mat="glass"):
    """A window: a dark edge and the glass on it."""
    up = lambda q, e: [(x, z + e) for x, z in q] if isinstance(q, list) else q + e; k.sheet(at, a, b, lo, hi, .0045, "gloss", nu, nv, r); k.sheet(at, a + edge, b - edge, up(lo, edge), up(hi, -edge), .0075, mat, nu, nv, max(r - edge * .6, 0))
def loop(k, at, a, b, lo, hi, w=.009): k.seam([at(a, z, 0) for z in seq(lo, hi, 6)] + [at(p, hi, 0) for p in seq(a, b, 6)[1:]] + [at(b, z, 0) for z in seq(hi, lo, 6)[1:]] + [at(p, lo, 0) for p in seq(b, a, 6)[1:]], w)
def lip(k, ax, mat="dark", w=.05):
    """An edge round a wheel opening."""
    c = k.c; R = c.r + .045
    for s in (-1, 1):
        side = k.flat(s); T = [t for t in seq(-pi / 2, pi / 2, 24) if c.r + R * cos(t) > c.floor + .02]; q = ((0, -.01), (.002, .016), (w, .016), (w + .008, -.004)); V = [side(ax + (R + o) * sin(t), c.r + (R + o) * cos(t), d) for t in T for o, d in q]; k.add(V, [(4 * i + j, 4 * i + j + 1, 4 * i + j + 5, 4 * i + j + 4) for i in range(len(T) - 1) for j in range(3)], mat, core=(0, ax, c.r))
def mirrors(k, w, y, z, h=.40, reach=.13):
    for s in (-1, 1):
        a = sorted((s * (w - .06), s * (w + reach * .55))); box(k, (a[0], y - .025, z + h * .78), (a[1], y + .005, z + h * .78 + .028), "dark"); box(k, (a[0], y - .025, z + .05), (a[1], y + .005, z + .078), "dark")
        b = sorted((s * (w + reach * .30), s * (w + reach * .30 + .17))); box(k, (b[0], y - .05, z), (b[1], y + .05, z + h), "dark", .025); m = (b[0] + b[1]) / 2; k.add([(m + x, y - .0515, z + h / 2 + v) for x, v in ((-.068, -h * .44), (.068, -h * .44), (.068, h * .44), (-.068, h * .44))], [(0, 1, 2, 3)], "chrome", core=(m, y, z + h / 2))
def wipers(k, w, z, n=2):
    at = k.round(1, 1)
    for i in range(n): a = mix(-w * .82, w * .06, i); b = a + w * .74; k.sheet(at, a, b, [(a, z), (b, z + .05)], [(a, z + .016), (b, z + .062)], .016, "dark", 8, 1)
def lamps(k, z, h, a, b, kind=0, lift=.012):
    """Headlamps of trucks and buses under one cover."""
    m = [("gloss", a, b, z, z + h, lift, .03), ("lens", a + .012, b - .012, z + .012, z + h - .012, lift + .003, .024)]; n = b - a
    if kind == 0: m += [("head", a + n * .10, a + n * .36, z + h * .2, z + h * .8, lift + .006, h * .28), ("head", a + n * .42, a + n * .66, z + h * .2, z + h * .8, lift + .006, h * .28), ("turn", a + n * .74, b - .025, z + h * .2, z + h * .8, lift + .006, .01)]
    else: m += [("head", a + n * .16, b - n * .16, z + h * .12, z + h * .42, lift + .006, .02), ("head", a + n * .16, b - n * .16, z + h * .48, z + h * .72, lift + .006, .02), ("turn", a + n * .16, b - n * .16, z + h * .79, z + h * .92, lift + .006, .006)]
    lamp(k, 1, 0, m)
def tails(k, a, b, z, h, lift=.010):
    """Upright rear lamps on the skin."""
    f = lambda t: z + h * t; lamp(k, -1, 0, [("gloss", a - .012, b + .012, z - .012, z + h + .012, lift, .012), ("tail", a, b, f(.58), f(1.), lift + .004, .008), ("turn", a, b, f(.38), f(.56), lift + .004, .008), ("back", a, b, f(.20), f(.36), lift + .004, .008), ("tail", a, b, f(0), f(.18), lift + .004, .008)])
def cab(k, y1, y0, w, z0, z1, belt, axle, rake=.26, style=0, crew=0., roof=.12, paint=None):
    """A driver's cab over the front axle."""
    c = k.c; k.body(y0, y1, w, z0, z1, paint, (axle,), .15, .07, roof, ((z0, .03), (z0 + .3, 0), (belt - .1, .02), (belt + .1, .05), (z1, rake)), lean=.07, belt=belt, bulge=.07); H = z1 - z0; f = k.round(1, 1); a = w * .985
    pane(k, f, -a, a, [(-a, belt + .10), (-a * .6, belt + .02), (a * .6, belt + .02), (a, belt + .10)], z1 - roof - .10, .10, .035, 30, 5); wipers(k, w, belt + .045)
    top = belt - .06; bar = z0 + .30
    if style == 0:
        k.sheet(f, -w * .72, w * .72, bar + .22, top, .008, "dark", 24, 3, .06); [k.sheet(f, -w * .67, w * .67, z - .014, z + .014, .017, "silver", 20, 1, .010) for z in seq(bar + .30, top - .08, 3)]
    elif style == 1:
        k.sheet(f, -w * .88, w * .88, top - .17, top, .008, "gloss", 26, 2, .04); k.sheet(f, -w * .55, w * .55, bar + .10, bar + .26, .008, "dark", 20, 2, .03); [k.sheet(f, -w * .52, w * .52, z - .008, z + .008, .014, "gloss", 16, 1) for z in (bar + .15, bar + .21)]
    else:
        k.sheet(f, -w * .60, w * .60, bar + .12, top - .06, .008, "gloss", 24, 3, .10); [k.sheet(f, -w * .55, w * .55, z - .010, z + .010, .015, "chrome", 20, 1, .008) for z in seq(bar + .20, top - .14, 5)]
    reach = w + (y1 - axle) - c.r - .30; k.sheet(f, -reach, reach, z0 + .01, bar, .030, "dark" if style != 1 else c.style["paint"], 44, 3, .03); lamps(k, z0 + .09 if style != 2 else bar + .10, .17 if style != 2 else .24, w * .62, w * 1.05, 0 if style != 2 else 1, .034 if style != 2 else .012); k.bumper = .036; plate(k, 1, z0 + .14)
    lo = max(z0 + .14, c.r + c.r + .10); front, back = y1 - .34, y0 + .10
    for s in (-1, 1):
        side = k.flat(s); m = back + crew; doors = [(m, front)] + ([(back + .02, m - .02)] if crew else [])
        for i, (a, b) in enumerate(doors):
            slope = rake * .55 if not i else 0; low = lo if a < axle + c.r + .1 and b > axle - c.r - .1 else z0 + .12
            k.seam([side(a, z, 0) for z in seq(low, z1 - roof - .02, 8)] + [side(y, z1 - roof - .02, 0) for y in seq(a, b - slope, 5)[1:]] + [side(mix(b - slope, b, min(1, t * 1.6)), mix(z1 - roof - .02, low, t), 0) for t in seq(0, 1, 9)[1:]] + [side(y, low, 0) for y in seq(b, a, 8)[1:]], .009)
            hi = z1 - roof - .08; e = b - .05; pane(k, side, a + .06, e, [(a + .06, belt + .04), (e - .30, belt + .04), (e - .06, belt - .06), (e, belt - .06)] if not i else belt + .04, [(a + .06, hi), (e - slope - .06, hi), (e, belt + .30)] if not i else hi, .04, .018, 14, 4)
            k.sheet(side, a + .07, a + .24, belt - .12, belt - .08, .022, "dark", 6, 1, .012)
        if z0 + .1 < lo: k.sheet(side, y0 + .04, axle - c.r - .08, z0 + .04, z0 + .12, .02, "dark", 8, 1, .01)
    lip(k, axle); mirrors(k, w, y1 - .30, belt + .12)
def frame(k, y0, y1, w, z, tank=True, guard=True, wheel=True):
    """The chassis under a load: rails, cross members, tank, side guards, mudguards and the lamps behind."""
    c = k.c; ax = c.axles[0]
    for s in (-1, 1):
        a = sorted((s * .36, s * .44)); box(k, (a[0], y0 + .06, z - .22), (a[1], y1, z), "dark", .01)
        if tank:
            b = sorted((s * .52, s * (w - .06))); front = c.axles[1] - c.r - .55; m = min(ax + c.r + 1.5, front - .5); box(k, (b[0], m, .44), (b[1], front, z - .10), "silver" if s > 0 else "dark", .06)
            if guard and m - .1 > ax + c.r + .3: [box(k, (sorted((s * (w - .07), s * (w - .03)))[0], ax + c.r + .16, h), (sorted((s * (w - .07), s * (w - .03)))[1], m - .06, h + .09), "silver", .012) for h in (.48, .70)]
        if wheel:                                                                # mudguards
            R = c.r + .06; T = seq(-1.35, 1.25, 16); x0, x1 = w - .02 - 2 * c.tyre - .03, w - .015
            for o, flip in ((R, 1), (R + .018, 0)): V = [(s * x, ax + o * sin(t), c.r + o * cos(t)) for t in T for x in (x0, x1)]; k.add(V, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(16)], "dark", core=(s * w, ax, 9. if flip else c.r))
            V = [(s * x1, ax + o * sin(t), c.r + o * cos(t)) for t in T for o in (R - .02, R + .018)]; k.add(V, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(16)], "dark", core=(0, ax, c.r))
    for y in seq(y0 + .4, y1 - .3, max(2, round((y1 - y0) / 1.1))): box(k, (-.37, y - .04, z - .18), (.37, y + .04, z - .04), "dark", .01)
    box(k, (-.12, y0 + .8, c.r - .1), (.12, c.axles[1] - .3, c.r + .1), "dark", .05); box(k, (-c.track, ax - .09, c.r - .09), (c.track, ax + .09, c.r + .09), "dark", .04)
    box(k, (-w + .04, y0 + .03, .46), (w - .04, y0 + .11, .60), "dark", .02)
    for s in (-1, 1):
        for a, b, m in ((.30, .44, "tail"), (.45, .53, "turn"), (.54, .62, "back")): q = sorted((s * (w - .06 - a + .22), s * (w - .06 - b + .22))); m = {"turn": "right" if s > 0 else "left"}.get(m, m); box(k, (q[0], y0 + .010, .485), (q[1], y0 + .035, .575), m, .008)
    k.add([(x, y0 + .020, z + .53) for x, z in ((-.26, -.055), (.26, -.055), (.26, .055), (-.26, .055))], [(0, 1, 2, 3)], "plate", core=(0, 0, .53))
def ribs(k, y0, y1, n, z0, z1, mat, d=.022, w=.035):
    for s in (-1, 1):
        for y in seq(y0, y1, n): k.sheet(k.flat(s), y - w, y + w, z0, z1, d, mat, 3, 3)
def start(L, W, fo, wb, r, tyre, seat, **q): y = L / 2 - fo; return Hull(tail=-L / 2, nose=L / 2, floor=.4, axles=(y - wb, y), mid=y - wb / 2, r=r, tyre=tyre, track=W / 2 - .03 - tyre, seat=seat, **q)

# ---------- trucks ----------
def load_box(k, y0, y1, w, z0, z1, mat, soft=False):
    """A closed body with doors behind, or one with curtains."""
    k.body(y0, y1, w, z0, z1, mat, (), .03, .03, .035, crown=.01, bulge=0, floor=False); box(k, (-w + .03, y0 + .03, z0 - .06), (w - .03, y1 - .03, z0 + .01), "dark", .01); r = k.round(-1, 1)
    k.seam([r(0, z, 0) for z in seq(z0 + .06, z1 - .08, 8)], .014); [k.seam([r(p, z, 0) for z in seq(z0 + .06, z1 - .08, 8)], .010) for p in (-w + .09, w - .09)]; [k.seam([r(p, z, 0) for p in seq(-w + .09, w - .09, 12)], .010) for z in (z0 + .06, z1 - .08)]
    for p in (-.52 * w, -.14 * w, .14 * w, .52 * w): k.sheet(r, p - .014, p + .014, z0 + .10, z1 - .12, .024, "silver", 2, 6); k.sheet(r, p - .03, p + .10, z0 + .62, z0 + .66, .034, "silver", 3, 1)
    for s in (-1, 1):
        side = k.flat(s); k.sheet(side, y0 + .04, y1 - .04, z0 + .01, z0 + .10, .012, "silver", 20, 1); k.sheet(side, y0 + .04, y1 - .04, z1 - .11, z1 - .03, .012, "silver", 20, 1)
        if soft:
            n = round((y1 - y0) / .62)
            for i, y in enumerate(seq(y0 + .25, y1 - .25, n)): k.sheet(side, y - .016, y + .016, z0 + .02, z1 - .11, .010, "dark", 2, 4)
        for y in seq(y0 + .15, y1 - .15, 4): k.sheet(side, y - .05, y + .05, z0 + .035, z0 + .075, .017, "amber", 3, 1)
def truck():
    k = start(7.9, 2.34, 1.32, 4.55, .47, .145, (2.72, 1.78, 1., 1.02)); w = 1.17; frame(k, -3.95, 2.2, w, .96); load_box(k, -3.92, 2.02, w, 1.02, 3.36, "fixed", True); cab(k, 3.95, 2.12, w - .02, .42, 2.92, 1.52, k.c.axles[1], .24, 0)
    k.body(2.14, 3.05, .98, 2.86, 3.34, None, (), .30, .08, .10, ((2.86, 0), (3.34, .42)), floor=False); return k
def boxtruck():
    k = start(6.4, 2.14, 1.12, 3.50, .385, .118, (1.98, 1.42, 1., .92), rim="steel"); w = 1.07; frame(k, -3.2, 1.6, w, .80, guard=False); load_box(k, -3.17, 1.42, w, .86, 3.02, "white"); cab(k, 3.2, 1.50, 1.0, .36, 2.30, 1.26, k.c.axles[1], .34, 1); return k
def deck(k, y0, y1, w, z, mat="liner"):
    box(k, (-w, y0, z - .11), (w, y1, z - .01), "dark", .015); n = 14
    for i in range(n): a = -w + .03 + i * (2 * w - .06) / n; box(k, (a, y0 + .03, z - .02), (a + (2 * w - .06) / n - .012, y1 - .03, z + .006), "floor", .003)
def sides(k, y0, y1, w, z, h, mat, n):
    """Boards that fold down round a deck."""
    for s in (-1, 1):
        x = sorted((s * (w - .035), s * w)); step = (y1 - y0) / n
        for i in range(n):
            a = y0 + i * step; box(k, (x[0], a + .012, z), (x[1], a + step - .012, z + h), mat, .01); o = sorted((s * w, s * (w + .014)))
            for q in seq(z + h * .22, z + h * .78, 2): box(k, (o[0], a + .06, q - .02), (o[1], a + step - .06, q + .02), mat, .006)
        for i in range(n + 1): a = y0 + i * step; box(k, (x[0] - .01, a - .025, z - .10), (x[1] + .01, a + .025, z + h + .02), "dark", .008)
    box(k, (-w + .04, y0 - .01, z), (w - .04, y0 + .025, z + h), mat, .01); box(k, (-w + .03, y1 - .05, z), (w - .03, y1, z + h + .42), "dark", .012)
def crate(k, x, y, z, a, b, h):
    box(k, (x - a / 2, y - b / 2, z + .10), (x + a / 2, y + b / 2, z + h), "carton", .012); box(k, (x - a / 2 + .01, y - b / 2, z), (x + a / 2 - .01, y + b / 2, z + .09), "floor", .008); box(k, (x - .03, y - b / 2 - .002, z + .10), (x + .03, y + b / 2 + .002, z + h + .002), "white", .001)
def minitruck():
    k = start(4.72, 1.70, .98, 2.52, .315, .092, (1.10, 1.22, 1., .72), rim="steel"); w = .85; frame(k, -2.36, 1.0, w, .60, guard=False, tank=False); z = .74; deck(k, -2.33, .80, w, z); sides(k, -2.33, .80, w, z, .34, k.c.style["paint"], 2); crate(k, -.30, .1, z, .95, .85, .62); crate(k, .22, -1.05, z, 1.0, .9, .48); cab(k, 2.36, .86, .80, .30, 1.98, 1.06, k.c.axles[1], .32, 1, roof=.10); return k
def flatbed():
    k = start(7.3, 2.30, 1.28, 4.15, .46, .14, (2.42, 1.62, 1., 1.0)); w = 1.15; frame(k, -3.65, 1.95, w, .94); z = 1.08; deck(k, -3.62, 1.78, w, z); box(k, (-w + .02, 1.72, z), (w - .02, 1.80, z + 1.12), "dark", .02)
    for s in (-1, 1):
        for y in seq(-3.4, 1.4, 6): a = sorted((s * (w - .06), s * w)); box(k, (a[0], y - .03, z), (a[1], y + .03, z + .62), "silver", .01)
    for x, y, h in ((-.52, 1.05, .95), (.52, 1.05, .80), (-.52, -.10, .80), (.52, -.10, .80), (0, -1.4, .62)): crate(k, x, y, z, 1.0, 1.0, h)
    cab(k, 3.65, 1.90, w - .03, .42, 2.62, 1.46, k.c.axles[1], .26, 2); return k
def tipper():
    k = start(6.7, 2.40, 1.35, 3.65, .50, .15, (2.02, 1.78, 1., 1.02)); w = 1.2; frame(k, -3.35, 1.5, w, 1.02, guard=False); z0, z1 = 1.12, 2.30; y0, y1 = -3.30, 1.38; q = [(x, z) for x, z in ((-.72, z0), (-w + .02, z0 + .42), (-w + .02, z1), (w - .02, z1), (w - .02, z0 + .42), (.72, z0))]
    for m, o in (("fixed", 0.), ("liner", .05)):
        p = [(-.72, z0), (-w + .03, z0 + .40), (-w + .03, z1)]; p = [(x + o * (x < -.72 or 0) + (o * .4 if x == -.72 else 0), z + (o if z < z1 else 0)) for x, z in p]; p = p + [(-x, z) for x, z in p[::-1]]; n = len(p); V = [(x, y, z) for y in (y0 + o, y1 - o) for x, z in p]; F = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]; k.add(V, F, m, flip=o > 0, core=(0, -1, 1.9)); 
        for y, s in ((y0 + o, -1), (y1 - o, 1)): k.add([(x, y, z) for x, z in p], [tuple(range(n))], m, core=(0, y - s if not o else y + s, 1.7))
    for s in (-1, 1):
        for y in seq(y0 + .04, y1 - .04, 7): a = sorted((s * (w - .035), s * (w + .02))); box(k, (a[0], y - .045, z0 + .42), (a[1], y + .045, z1), "fixed", .012)
        a = sorted((s * (w - .09), s * (w + .025))); box(k, (a[0], y0, z1 - .04), (a[1], y1, z1 + .06), "fixed", .015); b = sorted((s * (w - .035), s * (w + .012))); box(k, (b[0], y0, z0 + .38), (b[1], y1, z0 + .48), "fixed", .012)
    for x in seq(-.8, .8, 4): box(k, (x - .04, y0 - .03, z0 + .06), (x + .04, y0 + .01, z1), "fixed", .01)
    for y in (y0, y1): box(k, (-w + .02, y - .03, z1 - .04), (w - .02, y + .03, z1 + .06), "fixed", .015)
    U, Y = seq(-1.1, 1.1, 12), seq(y0 + .1, y1 - .1, 20); H = lambda x, y: 1.72 + .42 * (1 - (x / 1.15) ** 2) * (.55 + .45 * cos((y + .9) * 1.35)) + .035 * sin(9 * x + 5 * y) + .03 * sin(13 * y - 4 * x); m = len(U); k.add([(x, y, H(x, y)) for y in Y for x in U], [(j * m + i, j * m + i + 1, j * m + m + i + 1, j * m + m + i) for j in range(20) for i in range(m - 1)], "sand", core=(0, 0, -9.))
    k.body(1.30, 2.30, w - .10, 2.92, 3.02, "fixed", (), .05, .05, .03, floor=False); box(k, (-1.0, 1.30, 2.30), (1.0, 1.38, 2.96), "fixed", .01); cab(k, 3.35, 1.50, w - .03, .46, 2.80, 1.52, k.c.axles[1], .22, 0); return k
def garbage():
    k = start(8.4, 2.42, 1.40, 4.05, .49, .15, (3.0, 1.60, 1., 1.02)); w = 1.2; frame(k, -3.9, 2.3, w, 1.0, guard=False); k.body(-2.95, 2.12, w, 1.06, 3.28, "fixed", (), .10, .03, .22, crown=.03, bulge=0, floor=False); ribs(k, -2.7, 1.85, 6, 1.10, 3.02, "fixed", .03, .05)
    for s in (-1, 1): k.sheet(k.flat(s), -2.6, 1.75, 1.10, 1.22, .034, "silver", 20, 1)
    k.body(-4.2, -2.98, w - .01, .82, 3.18, "fixed", (), .03, .10, .16, rear=((.82, .02), (1.45, 0), (2.1, .30), (3.18, .72)), bulge=0, crown=.02, floor=False); r = k.round(-1, 1); k.sheet(r, -.98, .98, 1.18, 2.05, .006, "liner", 16, 5, .05); k.sheet(r, -1.0, 1.0, 1.08, 1.18, .05, "dark", 16, 1, .02); tails(k, 1.02, 1.12, .86, .32); lamp(k, -1, 0, [("amber", .70, .84, 2.72, 2.80, .02, .02)])
    for s in (-1, 1):
        side = k.flat(s); k.sheet(side, -3.75, -3.60, 1.2, 2.5, .05, "silver", 3, 6, .03)
        for i in range(5): z = .90 + i * .10; k.sheet(r, *sorted((s * (.04 + i * .19), s * (.15 + i * .19))), .88, .98, .012, "red" if i % 2 else "white", 3, 1)
    box(k, (-1.0, -4.28, .52), (1.0, -4.12, .60), "dark", .02); box(k, (-.14, 2.6, 2.92), (.14, 2.9, 3.05), "amber", .04); cab(k, 4.2, 2.22, w - .03, .40, 2.94, 1.38, k.c.axles[1], .20, 1); return k
def tanker():
    k = start(8.3, 2.40, 1.36, 4.55, .49, .15, (2.92, 1.80, 1., 1.02)); w = 1.2; frame(k, -4.15, 2.3, w, .98); y0, y1 = -4.02, 2.12; zc, a, b = 2.02, 1.17, .90; at = lambda t, r, d: (a * r * np.sign(cos(t)) * abs(cos(t)) ** .82, d, zc + b * r * np.sign(sin(t)) * abs(sin(t)) ** .82)
    for prof, m in (([(y0 - .12, .001), (y0 - .11, .35), (y0 - .07, .70), (y0, .94), (y0 + .06, 1.)] + [(y, 1.) for y in seq(y0 + .5, y1 - .5, 8)] + [(y1 - .06, 1.), (y1, .94), (y1 + .05, .70), (y1 + .08, .35), (y1 + .085, .001)], "steel"),): k.lathe(at, prof, 56, m, core=(0, -1, zc))
    for y in seq(y0 + .35, y1 - .35, 5): k.lathe(at, [(y - .035, 1.001), (y - .03, 1.014), (y + .03, 1.014), (y + .035, 1.001)], 56, "silver", core=(0, y, zc))
    box(k, (-.42, y0 + .2, zc + b - .03), (.42, y1 - .2, zc + b + .035), "dark", .01)
    for y in seq(y0 + 1.1, y1 - 1.1, 3): k.lathe(lambda t, r, d: (r * cos(t), y + r * sin(t), d), [(zc + b, .27), (zc + b + .13, .27), (zc + b + .16, .24), (zc + b + .17, .001)], 24, "silver", core=(0, y, zc + b))
    for s in (-1, 1): x = sorted((s * .47, s * .50)); box(k, (x[0], y0 + .3, zc + b + .30), (x[1], y1 - .3, zc + b + .33), "silver", .008); [box(k, (x[0], y - .015, zc + b - .05), (x[1], y + .015, zc + b + .31), "silver", .006) for y in seq(y0 + .3, y1 - .3, 6)]; q = sorted((s * .62, s * (w - .05))); box(k, (q[0], y0 + .3, 1.0), (q[1], y1 - .2, 1.22), "dark", .03)
    for x in (.62, .92): box(k, (x - .015, y0 - .16, .70), (x + .015, y0 - .13, zc + b + .05), "silver", .006)
    for z in seq(.75, zc + b, 8): box(k, (.62, y0 - .158, z - .012), (.92, y0 - .132, z + .012), "silver", .005)
    cab(k, 4.15, 2.30, w - .03, .42, 2.84, 1.50, k.c.axles[1], .24, 2); return k
def fire():
    k = start(8.2, 2.44, 1.42, 4.30, .50, .15, (2.95, 1.62, 2., 1.04), paint="fixed"); w = 1.22; ax = k.c.axles[0]; frame(k, -4.05, 1.4, w, .98, tank=False, wheel=False); k.body(-4.1, 1.32, w, .52, 2.98, "fixed", (ax,), .04, .06, .05, crown=.01, bulge=0); lip(k, ax); R = k.c.r + .12; r = k.round(-1, 1)
    def shutter(at, a, b, lo, hi): k.sheet(at, a, b, lo, hi, .006, "silver", 6, 2, .02); [k.sheet(at, a + .02, b - .02, z - .003, z + .003, .0095, "dark", 4, 1) for z in seq(lo + .06, hi - .06, round((hi - lo) / .085))]; k.sheet(at, (a + b) / 2 - .2, (a + b) / 2 + .2, lo + .05, lo + .09, .03, "dark", 4, 1, .01)
    for s in (-1, 1):
        side = k.flat(s); [shutter(side, a, b, lo, 2.62) for a, b, lo in ((-3.98, ax - R, .70), (ax - R + .06, ax + R - .06, 1.24), (ax + R, -.02, .70), (.04, 1.24, .70))]; k.sheet(side, -4.0, 1.24, 2.70, 2.86, .007, "white", 20, 1)
    shutter(r, -.72, .72, .95, 2.55); tails(k, .94, 1.10, .82, .50); plate(k, -1, .74)
    for s in (-1, 1):
        for i in range(4): k.sheet(r, *sorted((s * (.76 + .0 * i), s * .90)), 1.42 + i * .28, 1.55 + i * .28, .008, "white" if i % 2 else "red", 2, 1)
        x = sorted((s * .30, s * .34)); box(k, (x[0], -3.9, 3.08), (x[1], 1.2, 3.17), "silver", .01); x = sorted((s * (w - .10), s * (w - .06))); box(k, (x[0], -4.0, 3.10), (x[1], 1.2, 3.14), "silver", .01); [box(k, (x[0], y - .02, 2.95), (x[1], y + .02, 3.12), "silver", .006) for y in seq(-3.9, 1.1, 5)]
    for y in seq(-3.7, 1.0, 14): box(k, (-.31, y - .018, 3.105), (.31, y + .018, 3.14), "silver", .006)
    cab(k, 4.1, 1.42, w - .02, .42, 2.86, 1.42, k.c.axles[1], .16, 1, crew=1.12); f = k.round(1, 1); k.sheet(f, -1.0, 1.0, 1.02, 1.12, .012, "white", 24, 1); box(k, (-1.0, 3.25, 2.86), (1.0, 3.55, 2.90), "dark"); [box(k, (min(s * .22, s * 1.0), 3.24, 2.89), (max(s * .22, s * 1.0), 3.56, 3.02), "blue", .04) for s in (-1, 1)]; return k
# ---------- buses ----------
def glaze(k, s, y0, y1, n, lo, hi, gap=.035):
    side = k.flat(s); k.sheet(side, y0, y1, lo - .03, hi + .03, .0045, "gloss", 48, 3, .06); step = (y1 - y0) / n
    for i in range(n): a = y0 + i * step + gap; b = y0 + (i + 1) * step - gap + .02; k.sheet(side, a, b, lo, hi, .0075, "glass", 6, 3, .035)
def door(k, s, a, b, lo, hi):
    side = k.flat(s); k.sheet(side, a, b, lo, hi, .009, "gloss", 8, 6, .02); m = (a + b) / 2
    for p, q in ((a + .05, m - .03), (m + .03, b - .05)): k.sheet(side, p, q, lo + .12, hi - .10, .012, "glass", 4, 6, .03)
    k.sheet(side, m - .007, m + .007, lo, hi, .0125, "dark", 1, 6); loop(k, side, a - .008, b + .008, lo, hi + .008, .012)
def bus():
    k = start(11.6, 2.50, 2.70, 5.90, .48, .145, (3.9, 1.32, 9., 1.12), paint="fixed"); w = 1.25; A = k.c.axles; k.body(-5.8, 5.8, w, .33, 3.02, "fixed", A, .26, .20, .14, ((.33, .06), (.7, 0), (1.3, .02), (3.02, .24)), ((.33, .05), (.8, 0), (3.02, .10)), lean=.05, belt=1.3, bulge=.10); f, r = k.round(1, 1), k.round(-1, 1)
    pane(k, f, -1.34, 1.34, 1.05, 2.84, .14, .03, 34, 6); k.sheet(f, -.86, .86, 2.52, 2.74, .010, "gloss", 20, 2, .02); k.sheet(f, -.80, .80, 2.555, 2.705, .013, "sign", 20, 2, .01); wipers(k, 1.2, 1.10); lamps(k, .62, .20, .72, 1.28, 0); k.sheet(f, -.62, .62, .66, .80, .008, "dark", 16, 1, .03); plate(k, 1, .50); k.sheet(f, -1.5, 1.5, .34, .42, .010, "dark", 36, 1)
    glaze(k, -1, -5.0, 4.75, 7, 1.12, 2.50); glaze(k, 1, -5.0, 4.75, 7, 1.12, 2.50); door(k, 1, 3.92, 5.10, .40, 2.52); door(k, 1, -.55, .75, .40, 2.52)
    for s in (-1, 1):
        side = k.flat(s); [k.seam([side(y, z, 0) for z in seq(.36, 1.05, 5)], .007) for y in (-5.0, -4.2, -2.2, -1.2, 1.4, 2.2, 3.85)]; k.seam([side(y, 1.0, 0) for y in seq(-5.3, 3.8, 40)], .006); k.sheet(side, -5.3, A[0] - .56, .36, .40, .008, "dark", 6, 1); [k.sheet(side, y - .05, y + .05, .55, .59, .010, "amber", 3, 1) for y in (-1.8, -.8, 1.2)]
    lip(k, A[0]); lip(k, A[1]); pane(k, r, -.95, .95, 1.75, 2.62, .08); k.sheet(r, -.95, .95, .72, 1.52, .007, "dark", 16, 3, .04); [k.sheet(r, -.90, .90, z - .012, z + .012, .013, "gloss", 14, 1) for z in seq(.80, 1.44, 7)]; tails(k, 1.02, 1.16, .74, .78); plate(k, -1, .56); k.body(-3.6, .4, .92, 2.98, 3.22, "fixed", (), .25, .25, .09, floor=False); k.c.tail, k.c.nose = k.whole; mirrors(k, w, 5.42, 2.02, .42); return k
def coach():
    k = start(12.0, 2.52, 2.85, 6.15, .50, .15, (4.0, 1.75, 11., 1.13), paint="fixed"); w = 1.26; A = k.c.axles; k.body(-6.0, 6.0, w, .36, 3.50, "fixed", A, .32, .22, .22, ((.36, .08), (.75, 0), (1.25, .04), (3.50, .72)), ((.36, .06), (.9, 0), (3.5, .28)), lean=.07, belt=1.6, bulge=.14, crown=.03); f, r = k.round(1, 1), k.round(-1, 1)
    pane(k, f, -1.36, 1.36, 1.18, 3.26, .20, .03, 34, 7); wipers(k, 1.2, 1.24); lamps(k, .66, .24, .70, 1.34, 0); k.sheet(f, -.50, .50, .52, .66, .008, "dark", 14, 1, .03); plate(k, 1, .60); [k.sheet(f, -.56, .56, z - .01, z + .01, .012, "chrome", 16, 1, .008) for z in (.92, 1.0)]
    glaze(k, -1, -5.35, 4.55, 7, 1.72, 2.98, .012); glaze(k, 1, -5.35, 4.10, 7, 1.72, 2.98, .012); door(k, 1, 4.22, 5.06, .46, 2.75); door(k, 1, -1.2, -.35, .46, 1.66)
    for s in (-1, 1):
        side = k.flat(s); loop(k, side, 4.62 if s < 0 else 1.2, 5.05 if s < 0 else 2.55, .55, 1.5) if s > 0 else pane(k, side, 4.62, 5.12, 1.5, 2.5, .06); [loop(k, side, a, b, .44, 1.42, .010) for a, b in ((-.2, .95), (1.02, 2.3), (-2.2, -1.3))]; k.sheet(side, -5.6, 4.0, 1.54, 1.585, .008, "chrome", 50, 1); [k.sheet(side, y - .05, y + .05, .50, .54, .010, "amber", 3, 1) for y in (-1.8, .4, 1.8)]
        k.sheet(side, -5.5, A[0] - .7, .70, 1.25, .007, "dark", 8, 3, .03)
    lip(k, A[0], "dark"); lip(k, A[1], "dark"); pane(k, r, -1.0, 1.0, 2.05, 2.98, .12); k.sheet(r, -.8, .8, .80, 1.30, .007, "dark", 14, 3, .04); [k.sheet(r, -.76, .76, z - .010, z + .010, .012, "gloss", 12, 1) for z in seq(.88, 1.22, 4)]; loop(k, r, -.92, .92, .72, 1.88); tails(k, 1.04, 1.18, .86, .90); plate(k, -1, .62)
    k.body(-1.6, .6, .85, 3.46, 3.68, "fixed", (), .25, .25, .10, floor=False); k.c.tail, k.c.nose = k.whole
    for s in (-1, 1): a = sorted((s * 1.10, s * 1.36)); box(k, (a[0], 5.30, 2.82), (a[1], 5.36, 2.90), "dark", .02); a = sorted((s * 1.24, s * 1.40)); box(k, (a[0], 5.28, 2.36), (a[1], 5.40, 2.88), "dark", .04)
    return k
def school():
    k = start(8.9, 2.38, .98, 5.10, .47, .14, (2.55, 1.72, 8., 1.05), paint="fixed"); w = 1.19; A = k.c.axles; k.body(-4.45, 3.05, w, .52, 3.05, "fixed", (A[0],), .12, .10, .22, ((.52, 0), (1.5, 0), (3.05, .10)), ((.52, .02), (3.05, .06)), lean=.05, belt=1.5, bulge=.04, crown=.05); f, r = k.round(1, 1), k.round(-1, 1)
    pane(k, f, -1.12, 1.12, 1.66, 2.62, .08, .03, 28, 5); wipers(k, 1.1, 1.71)
    for e in (1, -1): lamp(k, e, 0, [("dark", .50, 1.06, 2.70, 2.92, .010, .02), ("amber", .55, .74, 2.735, 2.885, .016, .07), ("red", .82, 1.01, 2.735, 2.885, .016, .07)])
    for s in (-1, 1):
        side = k.flat(s); step = .66; a = -4.2; [pane(k, side, a + i * step + .02, a + (i + 1) * step - .03, 1.68, 2.42, .05, .016, 5, 4) for i in range(10 if s < 0 else 9)]; [k.sheet(side, -4.35, 2.95 if s < 0 else 1.75, z - .035, z + .035, .012, "dark", 50, 1) for z in (.80, 1.15, 1.52)]
        if s < 0: pane(k, side, 2.42, 2.92, 1.68, 2.45, .05, .016, 5, 4)
    door(k, 1, 1.88, 2.82, .58, 2.48); lip(k, A[0]); pane(k, r, -.42, .42, 1.62, 2.40, .05); [pane(k, r, *sorted((s * .55, s * 1.02)), 1.70, 2.35, .05) for s in (-1, 1)]; loop(k, r, -.48, .48, .62, 2.48); k.sheet(r, -1.25, 1.25, .54, .76, .03, "dark", 24, 2, .02); lamp(k, -1, 0, [("dark", .60, 1.06, 1.18, 1.42, .008, .02), ("tail", .63, .82, 1.21, 1.39, .013, .05), ("turn", .85, 1.03, 1.21, 1.39, .013, .05), ("back", .66, .78, .98, 1.08, .010, .04)]); plate(k, -1, .90)
    box(k, (.45, -4.40, 3.03), (.85, -3.9, 3.09), "white", .02); box(k, (-.35, -.9, 3.06), (.35, -.2, 3.14), "white", .02)
    k.body(2.92, 4.40, .98, .52, 1.50, "fixed", (), .20, .04, .16, ((.52, 0), (1.05, .02), (1.5, .16)), lean=.10, belt=.9, bulge=.10, floor=False, crown=.05); f = k.round(1, 1); k.sheet(f, -.48, .48, .78, 1.28, .008, "dark", 16, 3, .04); [k.sheet(f, -.45, .45, z - .012, z + .012, .016, "chrome", 14, 1) for z in seq(.86, 1.20, 5)]; lamp(k, 1, 0, [("chrome", .56, .84, .92, 1.18, .010, .05), ("lens", .575, .825, .935, 1.165, .014, .045), ("head", .60, .80, .95, 1.15, .017, .09), ("turn", .60, .80, 1.21, 1.26, .012, .01)]); f = k.round(1, 1); k.seam([f(p, 1.34, 0) for p in seq(-1.1, 1.1, 24)], .008)
    ax = A[1]; R = k.c.r + .07                                                  # wings over the front wheels
    for s in (-1, 1):
        T = seq(-1.75, 1.62, 26); x0, x1 = .84, w - .03; P = ((x0, .06), (x0 + .1, .10), (x1 - .10, .10), (x1 - .03, .08), (x1, .03), (x1, -.03), (x1 - .02, -.03)); m = len(P); V = [(s * x, ax + (R + o) * sin(t) * (1.0 if t < 0 else .98), max(.50, k.c.r + (R + o) * cos(t))) for t in T for x, o in P]; k.add(V, [(m * i + j, m * i + j + 1, m * i + m + j + 1, m * i + m + j) for i in range(26) for j in range(m - 1)], "fixed", core=(s * .6, ax, k.c.r)); V = [(s * x, ax + (R - .01) * sin(t), max(.50, k.c.r + (R - .01) * cos(t))) for t in T for x in (.5, x1 - .02)]; k.add(V, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(26)], "well", core=(s * .8, ax, 9.))
    k.c.tail, k.c.nose = k.whole; box(k, (-w + .02, 4.33, .46), (w - .02, 4.45, .72), "dark", .04); k.add([(x, 4.452, .59 + z) for x, z in ((-.26, -.055), (.26, -.055), (.26, .055), (-.26, .055))], [(0, 1, 2, 3)], "plate", core=(0, 0, .59)); box(k, (-.45, -4.2, .40), (.45, 4.2, .56), "dark", .03); mirrors(k, w, 2.98, 1.80, .36); return k
def parcel():
    k = start(6.7, 2.16, .98, 3.95, .395, .125, (1.75, 1.50, 1., .95), rim="steel"); w = 1.08; A = k.c.axles; k.body(-3.35, 2.92, w, .42, 2.92, None, A[:1], .16, .08, .10, ((.42, 0), (1.3, 0), (2.92, .34)), lean=.03, belt=1.3, bulge=.05, crown=.02, low=[(-3.35, .42), (1.655, .42), (1.665, 1.0), (2.92, 1.0)]); f, r = k.round(1, 1), k.round(-1, 1); a = 1.03
    pane(k, f, -a, a, 1.42, 2.42, .08, .03, 28, 5); wipers(k, 1.0, 1.47)
    for s in (-1, 1):
        side = k.flat(s); pane(k, side, 1.72, 2.42, 1.42, 2.30, .06, .018, 7, 4); loop(k, side, 1.46, 2.50, 1.0, 2.44, .010); [k.sheet(side, a0, a1, z - .02, z + .02, .010, "silver", 20, 1) for a0, a1, z in ((-3.2, A[0] - .56, .62), (A[0] + .56, 1.35, .62), (-3.2, 1.35, 1.38))]; k.sheet(side, -3.2, 1.35, 2.70, 2.75, .010, "silver", 40, 1); k.sheet(side, 1.50, 1.66, 1.30, 1.34, .02, "dark", 4, 1, .01)
    lip(k, A[0]); loop(k, r, -.80, .80, .72, 2.45, .012); k.seam([r(0, z, 0) for z in seq(.72, 2.45, 8)], .012); [pane(k, r, *sorted((s * .14, s * .66)), 1.65, 2.15, .04) for s in (-1, 1)]; tails(k, .88, 1.0, .78, .55); k.sheet(r, -1.15, 1.15, .44, .62, .04, "dark", 24, 2, .02); plate(k, -1, .86); lamp(k, -1, 0, [("tail", .84, .98, 2.62, 2.68, .012, .01)])
    k.body(1.62, 3.35, w - .015, .38, 1.36, None, A[1:], .20, .04, .20, ((.38, .03), (.62, 0), (.95, .03), (1.36, .22)), lean=.05, belt=.8, bulge=.09, crown=.05); f = k.round(1, 1); k.sheet(f, -.50, .50, .72, 1.02, .008, "dark", 18, 3, .05); [k.sheet(f, -.47, .47, z - .010, z + .010, .015, "silver", 14, 1) for z in (.80, .87, .94)]; lamps(k, .74, .22, .58, 1.06, 0); k.sheet(f, -1.42, 1.42, .39, .58, .028, "dark", 40, 2, .03); k.bumper = .036; plate(k, 1, .485); lip(k, A[1]); k.c.tail, k.c.nose = k.whole; mirrors(k, w, 2.52, 1.50, .34); return k
KINDS = dict(truck=truck, box=boxtruck, flatbed=flatbed, tipper=tipper, garbage=garbage, tanker=tanker, fire=fire, minitruck=minitruck, parcel=parcel, bus=bus, coach=coach, school=school)
def draw(name): k = KINDS[name](); k.c.tail, k.c.nose = k.whole; k.c.seat = (k.c.seat[0], *k.c.seat[1:]); return k

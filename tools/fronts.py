"""blender -b --factory-startup --python tools/fronts.py -- OUT.npz     Models house fronts for tools/trees.py to put into assets/detail.lsp.
Six styles of ten modules, 3 m wide and high, like those of the city pack: x -3..0, y into the wall (the street is at -y), z up. What stands behind y = .28 is hidden by the house.
Materials are names of meshes of the city pack whose material is used (`glass`: its window glass), with a factor on the colour; `#...` are plain colours."""
import sys
import bmesh, bpy, numpy as np
from mathutils import Matrix, Vector
METAL, WOOD, PALE = "#.030,.032,.036,.38,.6", "#.20,.12,.07,.55,0", "#.62,.61,.58,.45,0"
class Part:
    """Shapes of one module, each with its material and the first level of detail that does without it."""
    def __init__(o): o.s = []
    def box(o, m, x, y, z, bevel=.012, until=9): o.s.append(("box", m, (x, y, z), bevel, until))
    def sweep(o, m, profile, x=(-3, 0), until=9): o.s.append(("sweep", m, (profile, x), 0, until))         # profile: (y, z) from below, the open side at the wall
    def prism(o, m, pts, y, bevel=.01, until=9): o.s.append(("prism", m, (pts, y), bevel, until))           # pts: (x, z) counter-clockwise from the street
    def mesh(o, level):
        """{material: (n, 3, 3) triangles}"""
        out = {}
        for kind, m, a, bevel, until in o.s:
            if level >= until: continue
            b = bmesh.new()
            if kind == "box":
                (x0, x1), (y0, y1), (z0, z1) = a; bmesh.ops.create_cube(b, size=1, matrix=Matrix.Translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)) @ Matrix.Diagonal((x1 - x0, y1 - y0, z1 - z0, 1))); bevel = min(bevel, .3 * min(x1 - x0, y1 - y0, z1 - z0))
            elif kind == "sweep":
                p, (x0, x1) = a; l, r = [[b.verts.new((x, y, z)) for y, z in p] for x in (x0, x1)]; n = len(p); [b.faces.new((l[i], r[i], r[i + 1], l[i + 1])) for i in range(n - 1)]; b.faces.new(l[::-1]); b.faces.new(r)
            else:
                p, (y0, y1) = a; f, k = [[b.verts.new((x, y, z)) for x, z in p] for y in (y0, y1)]; n = len(p); b.faces.new(f); b.faces.new(k[::-1]); [b.faces.new((f[i], k[i], k[(i + 1) % n], f[(i + 1) % n])) for i in range(n)]
            if kind != "sweep": bmesh.ops.recalc_face_normals(b, faces=b.faces)
            if bevel and level == 0: bmesh.ops.bevel(b, geom=[e for e in b.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > .5], offset=bevel, segments=1, affect="EDGES", profile=.5, clamp_overlap=True)
            bmesh.ops.triangulate(b, faces=b.faces); t = np.array([[v.co[:] for v in f.verts] for f in b.faces]); b.free()
            # what lies against the house or beside the module cannot be seen
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; k = ~((n[:, 1] > .99) & (t[..., 1].min(1) > -.001)); out.setdefault(m, []).append(t[k])
        return {m: np.concatenate(v) for m, v in out.items() if sum(map(len, v))}
def wall(p, m, holes, front=0.):
    """The wall with openings (x0, x1, z0, z1) side by side, as deep as the reveals of its windows."""
    x = -3.
    for x0, x1, z0, z1 in sorted(holes):
        if x0 > x: p.box(m, (x, x0), (front, .29), (0, 3), 0)
        if z0 > 0: p.box(m, (x0, x1), (front, .29), (0, z0), 0)
        if z1 < 3: p.box(m, (x0, x1), (front, .29), (z1, 3), 0)
        x = x1
    if x < 0: p.box(m, (x, 0), (front, .29), (0, 3), 0)
def window(p, h, frame=METAL, bars=(1, 1), y=.17, t=.05, thin=.026, glass="glass"):
    """Frame, bars and glass in an opening. bars: panes across and up."""
    x0, x1, z0, z1 = h; p.box(glass, (x0, x1), (y + .035, y + .04), (z0, z1), 0)
    for a in ((x0, x0 + t), (x1 - t, x1)): p.box(frame, a, (y, y + .07), (z0, z1), .006, 3)
    for a in ((z0, z0 + t), (z1 - t, z1)): p.box(frame, (x0, x1), (y, y + .07), a, .006, 3)
    for k in range(1, bars[0]): x = x0 + (x1 - x0) * k / bars[0]; p.box(frame, (x - thin, x + thin), (y + .008, y + .062), (z0, z1), .005, 3)
    for k in range(1, bars[1]): z = z0 + (z1 - z0) * k / bars[1]; p.box(frame, (x0, x1), (y + .008, y + .062), (z - thin, z + thin), .005, 3)
def door(p, h, wood=WOOD, y=.16, top=2.25):
    x0, x1, z0, z1 = h; mid = (x0 + x1) / 2; window(p, (x0, x1, top, z1), wood, (2, 1), y)
    for a, e in ((x0, mid - .004), (mid + .004, x1)):
        p.box(wood, (a, e), (y, y + .05), (z0 + .02, top), .006); w = e - a
        p.box("glass", (a + .13, e - .13), (y - .008, y), (1.05, top - .16), 0, 3); p.box(wood, (a + .11, e - .11), (y - .014, y), (.20, .88), .012, 2)
        for u in ((a + .10, a + .13), (e - .13, e - .10)): p.box(wood, u, (y - .02, y), (1.02, top - .13), .004, 2)
    p.box("#.45,.36,.18,.3,1", (mid - .055, mid - .03), (y - .07, y - .045), (.95, 1.25), .008, 2); p.box("#.45,.36,.18,.3,1", (mid + .03, mid + .055), (y - .07, y - .045), (.95, 1.25), .008, 2); p.box("box_wall_concrete_wall_003", (x0 - .1, x1 + .1), (-.24, .2), (-.02, .06), .01)
def railing(p, x, y, z, high=1.02, gap=.11, m=METAL):
    """Uprights and rails along the front, with its two returns to the wall."""
    p.box(m, x, (y - .02, y + .02), (z + high - .04, z + high), .008); p.box(m, x, (y - .012, y + .012), (z + .08, z + .105), .004, 3); n = int((x[1] - x[0]) / gap)
    for k in range(n + 1): u = x[0] + .01 + (x[1] - x[0] - .02) * k / n; p.box(m, (u - .007, u + .007), (y - .007, y + .007), (z + .1, z + high - .03), 0, 2)
    for u in (x[0] + .015, x[1] - .015): p.box(m, (u - .015, u + .015), (y, 0), (z + high - .04, z + high), .005, 3); [p.box(m, (u - .007, u + .007), (y + (0 - y) * k / 6 - .007, y + (0 - y) * k / 6 + .007), (z + .1, z + high - .03), 0, 2) for k in range(1, 6)]
def mould(d, z, h): return [(0, z), (-d * .30, z), (-d * .36, z + h * .22), (-d * .52, z + h * .30), (-d * .60, z + h * .52), (-d * .86, z + h * .62), (-d, z + h * .72), (-d, z + h * .92), (-d * .94, z + h), (0, z + h)]      # a cornice
STYLES = []
def style(f): STYLES.append(f); return f
@style
def warehouse(k):
    """Brick piers in front of steel windows with many panes."""
    p = Part(); m, s = "box_wall_red_brick_03", "box_wall_sandstone_brick_wall_0"; hole = dict(large=(-2.62, -.38, .72, 2.62), double=(-2.62, -.38, .72, 2.62), small=(-2.2, -.8, .9, 2.55), g_window=(-2.62, -.38, .62, 2.72), g_double=(-2.62, -.38, .62, 2.72), g_door=(-2.3, -.7, 0, 2.75)).get(k)
    if k in ("wall", "plain", "crown") or hole: wall(p, m, [hole] if hole else []) if k != "crown" else None
    if k == "crown":
        p.box(m, (-3, 0), (0, .29), (0, .85), 0); p.sweep(s, mould(.30, .50, .26)); p.box(s, (-3, 0), (-.05, .32), (.85, .95), .015)
        for i in range(10): p.box(m, (-2.93 + i * .3, -2.79 + i * .3), (-.13, 0), (.28, .50), .008, 2)
        return p
    if k == "pier": p.box(m, (-.16, .16), (-.14, .02), (0, 3), .012); p.box(s, (-.19, .19), (-.17, .02), (0, .42), .015, 3); return p
    if hole:
        x0, x1, z0, z1 = hole
        if k == "g_door": door(p, hole, "#.05,.09,.075,.42,0")
        else: window(p, hole, METAL, (2 if k == "small" else 4, 4 if k[0] == "g" else 3 if k != "double" else 4), .20); p.box(s, (x0 - .09, x1 + .09), (-.09, .20), (z0 - .11, z0), .014)
        n = int((x1 - x0 + .3) / .085); [p.box(m, (x0 - .15 + i * .085, x0 - .15 + i * .085 + .073), (-.03, .01), (z1, z1 + .24), .005, 1) for i in range(n)]; p.box(m, (x0 - .15, x1 + .15), (-.026, .01), (z1 + .003, z1 + .237), 0, 3)
    p.box(m, (-3, -2.8), (-.10, 0), (0, 3), .010); p.box(m, (-.2, 0), (-.10, 0), (0, 3), .010)
    if k[0] != "g": p.box(m, (-3, 0), (-.05, 0), (2.90, 3.0), .008, 3); p.box(s, (-3, 0), (-.08, 0), (0, .10), .012, 3)
    return p
@style
def stucco(k):
    """Smooth render, wide aluminium windows, glass balustrades."""
    p = Part(); m, s = "box_wall_white_stucco", "box_wall_concrete_wall_003"; hole = dict(large=(-2.75, -.25, .12, 2.5), double=(-2.6, -.4, .82, 2.45), small=(-2.05, -.95, .82, 2.45), g_window=(-2.8, -.2, .25, 2.6), g_double=(-2.8, -.2, .25, 2.6), g_door=(-2.35, -.65, 0, 2.6)).get(k)
    if k == "crown": p.box(m, (-3, 0), (0, .29), (0, .72), 0); p.box(s, (-3, 0), (-.07, .34), (.72, .80), .012); p.box(s, (-3, 0), (-.012, 0), (.02, .06), .004, 2); return p
    if k == "pier": p.box(m, (-.16, .16), (-.03, .02), (0, 3), .008); return p
    wall(p, m, [hole] if hole else [])
    if hole:
        x0, x1, z0, z1 = hole
        if k == "g_door": door(p, hole, "#.055,.057,.06,.35,.5"); p.box(s, (x0 - .35, x1 + .35), (-1.0, 0), (2.68, 2.80), .015)
        else: window(p, hole, "#.055,.057,.06,.35,.5", (3 if x1 - x0 > 2 else 1, 1), .20, .045, .028); p.box("#.10,.10,.105,.4,.7", (x0 - .02, x1 + .02), (-.045, .2), (z0 - .03, z0), .006)
        if k == "large":                                                         # a balcony with a glass front
            p.box(s, (-2.95, -.05), (-1.12, 0), (-.07, .09), .014); p.box("glass", (-2.90, -.10), (-1.075, -1.06), (.16, 1.08), 0); p.box("#.42,.43,.44,.3,.9", (-2.92, -.08), (-1.09, -1.045), (1.08, 1.12), .008); [p.box("#.42,.43,.44,.3,.9", (x - .02, x + .02), (-1.095, -1.055), (.09, 1.09), .005, 3) for x in (-2.9, -1.95, -1.05, -.1)]
            for x in (-2.91, -.09): p.box("glass", (x - .006, x + .006), (-1.06, 0), (.16, 1.08), 0, 3); p.box("#.42,.43,.44,.3,.9", (x - .02, x + .02), (-1.07, 0), (1.08, 1.12), .006, 3)
    if k[0] == "g": p.box("box_wall_granite_tile_03", (-3, 0) if not hole else (-3, hole[0]), (-.02, 0), (0, .5), .005, 3); hole and p.box("box_wall_granite_tile_03", (hole[1], 0), (-.02, 0), (0, .5), .005, 3)
    p.box(s, (-3, 0), (-.010, 0), (2.955, 2.985), .003, 1); return p
@style
def frame(k):
    """A concrete frame with fins in front of ribbon windows."""
    p = Part(); m, s = "box_wall_precast_concrete_wall", "box_wall_concrete_panels"; glazed = k in ("large", "double", "small", "g_window", "g_double"); hole = (-2.9, -.1, .85 if k[0] != "g" else .2, 2.62) if glazed else (-2.3, -.7, 0, 2.62) if k == "g_door" else None
    if k == "crown": p.box(m, (-3, 0), (-.18, .29), (0, .9), .02); p.box(s, (-3, 0), (-.24, .34), (.90, 1.0), .015); p.box("#.02,.02,.02,.8,0", (-3, 0), (-.19, -.17), (.10, .13), 0, 2); return p
    if k == "pier": p.box(m, (-.17, .17), (-.30, .02), (0, 3), .025); return p
    wall(p, s, [hole] if hole else []); p.box(m, (-3, 0), (-.18, 0), (2.68, 3.0), .02); p.box("#.02,.02,.02,.8,0", (-3, 0), (-.182, -.17), (2.985, 3.0), 0, 2)
    if k == "g_door": door(p, hole, "#.035,.037,.04,.35,.6")
    elif glazed:
        window(p, hole, "#.055,.05,.045,.35,.7", (4, 1), .19, .05, .03); n = dict(large=5, double=3, small=9).get(k, 0); p.box("#.12,.115,.11,.4,.6", (-2.9, -.1), (-.05, .19), (hole[2] - .04, hole[2]), .008)
        for i in range(n): x = -2.9 + 2.8 * i / (n - 1) if n > 1 else -1.5; p.box(m if k != "small" else "#.24,.155,.085,.5,0", (x - .035, x + .035), (-.18 if n < 9 else -.22, .02), (.0, 2.70), .010)
    elif k in ("wall", "plain"): [p.box("#.05,.05,.05,.8,0", (x - .008, x + .008), (-.002, 0), (0, 2.68), 0, 1) for x in (-2, -1)]
    return p
@style
def palace(k):
    """Dressed stone: surrounds, pediments on brackets, rusticated ground floor."""
    p = Part(); m, s = "box_wall_stone_tile_wall", "box_wall_white_sandstone_bricks"; s = "box_wall_beige_wall_001"; hole = dict(large=(-2.1, -.9, .42, 2.45), double=(-2.45, -.55, .70, 2.42), small=(-2.0, -1.0, .80, 2.30), g_window=(-2.2, -.8, .72, 2.55), g_double=(-2.2, -.8, .72, 2.55), g_door=(-2.25, -.75, 0, 2.7)).get(k)
    if k == "crown":
        p.box(m, (-3, 0), (0, .29), (0, .60), 0); p.sweep(s, mould(.62, .62, .34)); p.sweep(s, mould(.12, .0, .12), until=3); p.box(s, (-3, 0), (.0, .32), (.96, 1.16), .015)
        for i in range(6): x = -2.75 + i * .5; p.prism(s, [(x - .07, .30), (x + .07, .30), (x + .08, .64), (x - .08, .64)], (-.36, 0), .012, 3)
        for i in range(15): p.box(s, (-2.98 + i * .2, -2.86 + i * .2), (-.16, 0), (.52, .62), .006, 1)
        return p
    if k == "pier":
        for i in range(8): w = .20 if i % 2 else .15; p.box(s, (-w, w), (-.065, .02), (i * .375 + .008, i * .375 + .367), .016)
        return p
    wall(p, m, [hole] if hole else [])
    if k[0] == "g":                                                             # courses of blocks with wide joints
        for i in range(8):
            z = (i * .375 + .012, i * .375 + .363); spans = [(-3., 0.)] if not hole or z[1] < hole[2] or z[0] > hole[3] else [(-3., hole[0]), (hole[1], 0.)]
            for a, e in spans:
                n = max(1, round((e - a) / .75)); o = .5 if i % 2 and n > 1 else 0; cut = sorted({a, e, *[a + (e - a) * (j + o) / n for j in range(n + 1) if a < a + (e - a) * (j + o) / n < e]}); [p.box(s, (c + .008, d - .008), (-.06, 0), z, .018, 2) for c, d in zip(cut, cut[1:])]
                p.box(s, (a, e), (-.045, 0), z, 0, 3) if False else None
    else: p.sweep(s, mould(.10, .0, .13), until=3)
    if hole:
        x0, x1, z0, z1 = hole; mid = (x0 + x1) / 2
        if k == "g_door": door(p, hole, "#.10,.045,.03,.4,0")
        else: window(p, hole, PALE, (2, 1), .19, .06, .035); window(p, (x0, x1, z0 + (z1 - z0) * .68, z0 + (z1 - z0) * .68 + .055), PALE, (1, 1), .185, .02)
        if k[0] != "g":
            for a in ((x0 - .17, x0), (x1, x1 + .17)): p.box(s, a, (-.055, .05), (z0, z1), .012); p.box(s, (a[0] + .04, a[1] - .04), (-.075, -.05), (z0 + .1, z1 - .1), .01, 1)
            p.box(s, (x0 - .17, x1 + .17), (-.055, .05), (z1, z1 + .15), .012); p.box(s, (x0 - .24, x1 + .24), (-.16, .19), (z0 - .10, z0), .018); [p.prism(s, [(x - .05, z0 - .32), (x + .05, z0 - .32), (x + .07, z0 - .10), (x - .07, z0 - .10)], (-.12, 0), .012, 2) for x in (x0 - .10, x1 + .10)]
            if k == "large": p.sweep(s, mould(.20, z1 + .15, .09), (x0 - .30, x1 + .30)); p.prism(s, [(x0 - .30, z1 + .24), (x1 + .30, z1 + .24), (mid, z1 + .50)], (-.10, 0), .012); p.prism(m, [(x0 - .10, z1 + .27), (x1 + .10, z1 + .27), (mid, z1 + .42)], (-.115, -.09), 0, 2); railing(p, (x0 - .05, x1 + .05), -.14, z0 - .02, .72, .12)
            else: p.sweep(s, mould(.17, z1 + .15, .12), (x0 - .24, x1 + .24)); p.prism(s, [(mid - .08, z1 - .02), (mid + .08, z1 - .02), (mid + .11, z1 + .17), (mid - .11, z1 + .17)], (-.10, .0), .012, 2)
    return p
@style
def bays(k):
    """Pale brick with bay windows."""
    p = Part(); m, s = "box_wall_yellow_brick", "box_wall_white_stucco"; hole = dict(double=(-2.3, -.7, .75, 2.4), small=(-2.0, -1.0, .75, 2.4), g_window=(-2.4, -.6, .6, 2.55), g_double=(-2.4, -.6, .6, 2.55), g_door=(-2.1, -.9, 0, 2.6)).get(k); white = "#.66,.66,.64,.4,0"
    if k == "crown":
        p.box(m, (-3, 0), (0, .29), (0, .55), 0); p.sweep(s, mould(.38, .42, .26)); p.box("#.11,.115,.13,.7,0", (-3, 0), (-.30, .5), (.68, .73), .008); [p.box(s, (-2.9 + i * .6, -2.78 + i * .6), (-.24, 0), (.18, .44), .014, 2) for i in range(5)]; return p
    if k == "pier": p.box(m, (-.16, .16), (-.045, .02), (0, 3), .010); return p
    if k == "large":                                                            # the bay: a box 65 cm deep with slanted cheeks
        a, e, d, i = -2.72, -.28, -.65, .42; wall(p, m, [(a + .05, e - .05, .02, 2.95)]); z0, z1 = .78, 2.42; out = [(a, 0.), (a + i, d), (e - i, d), (e, 0.)]
        def slab(mat, z, grow, bevel=.012, until=9): q = [(a - grow, 0.02), (a + i - grow * .6, d - grow), (e - i + grow * .6, d - grow), (e + grow, .02)]; p.s.append(("plan", mat, (q, z), bevel, until))
        slab(s, (0, z0), 0.); slab(s, (z1, 3.0), 0.); slab(s, (z0 - .07, z0), .06); slab(s, (z1 + .02, z1 + .12), .05); slab(s, (2.86, 2.95), .04, .012, 3); slab("glass", (z0, z1), -.045, 0)
        for (x0, y0), (x1, y1) in zip(out, out[1:]):
            n = 3 if y0 == y1 else 2
            for j in range(n): f = j / (n - 1); x, y = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f; w = .045 if j in (0, n - 1) else .03; p.box(white, (x - w, x + w), (y - w + .02, y + w + .02), (z0, z1), .008, 3)
        p.s.append(("plan", white, ([(a - .005, .02), (a + i - .003, d - .005), (e - i + .003, d - .005), (e + .005, .02)], (1.86, 1.91)), .004, 2))
        for x0, x1 in ((a + i + .06, (a + e) / 2 - .06), ((a + e) / 2 + .06, e - i - .06)): p.box(white, (x0, x1), (d - .015, d + .01), (.16, z0 - .16), .02, 2)
        return p
    wall(p, m, [hole] if hole else []); p.box(s, (-3, 0), (-.03, 0), (2.86, 2.96), .010, 3)
    if hole:
        x0, x1, z0, z1 = hole
        if k == "g_door": door(p, hole, "#.035,.07,.14,.35,0"); p.sweep(s, mould(.45, 2.66, .16), (x0 - .35, x1 + .35)); [p.prism(s, [(x - .06, 2.28), (x + .06, 2.28), (x + .07, 2.67), (x - .07, 2.67)], (-.32, 0), .014, 3) for x in (x0 - .2, x1 + .2)]
        else: window(p, hole, white, (2, 2), .13, .06, .03); p.box(s, (x0 - .08, x1 + .08), (-.10, .13), (z0 - .09, z0), .014); p.prism(s, [(x0 - .12, z1), (x1 + .12, z1), (x1 + .20, z1 + .24), (x0 - .20, z1 + .24)], (-.035, .0), .008, 3); p.prism(s, [((x0 + x1) / 2 - .07, z1 - .03), ((x0 + x1) / 2 + .07, z1 - .03), ((x0 + x1) / 2 + .11, z1 + .29), ((x0 + x1) / 2 - .11, z1 + .29)], (-.065, .0), .010, 2)
    return p
@style
def tube(k):
    """A narrow town house of the tropics: tiled front, balconies with iron rails, shutters, sun breakers."""
    p = Part(); m, s = "box_wall_yellow_plaster", "box_wall_white_rough_plaster"; green = "#.05,.13,.10,.5,0"; hole = dict(large=(-2.35, -.65, .10, 2.35), double=(-2.45, -.55, .85, 2.3), small=(-1.95, -1.05, .85, 2.3), g_window=(-2.7, -.3, .1, 2.6), g_double=(-2.7, -.3, .1, 2.6), g_door=(-2.2, -.8, 0, 2.5)).get(k)
    if k == "crown": p.box(m, (-3, 0), (0, .29), (0, .18), 0); p.sweep(s, mould(.34, .10, .16)); [p.prism(s, [(x - .05, .26), (x + .05, .26), (x + .07, .50), (x + .04, .74), (x - .04, .74), (x - .07, .50)], (-.05, .05), .012, 3) for x in np.linspace(-2.85, -.15, 13)]; p.box(s, (-3, 0), (-.10, .12), (.74, .86), .015); return p
    if k == "pier": p.box(s, (-.16, .16), (-.06, .02), (0, 3), .012); p.box(s, (-.20, .20), (-.10, .02), (2.72, 2.9), .015, 3); return p
    wall(p, m, [hole] if hole else []); p.box(s, (-3, 0), (-.045, 0), (2.88, 3.0), .012, 3)
    if hole:
        x0, x1, z0, z1 = hole
        if k == "g_door": door(p, hole, green)
        else: window(p, hole, green, (4 if k[0] == "g" else 2, 2 if k != "large" else 1), .20, .055, .03)
        if k in ("double", "small"):
            w = (x1 - x0) / 2 * .92
            for a in ((x0 - w - .02, x0 - .02), (x1 + .02, x1 + w + .02)) if k == "small" else ():
                p.box(green, a, (-.05, -.012), (z0, z1), .006); [p.box(green, (a[0] + .05, a[1] - .05), (-.064, -.048), (z, z + .035), .004, 1) for z in np.arange(z0 + .07, z1 - .08, .062)]
            p.box(s, (x0 - .15, x1 + .15), (-.42, 0), (z1 + .06, z1 + .13), .012); p.box(s, (x0 - .08, x1 + .08), (-.10, .2), (z0 - .08, z0), .012)
        if k == "large": p.box(s, (-2.85, -.15), (-1.05, 0), (-.10, .06), .016); p.sweep(s, mould(.14, -.10, .10), (-2.85, -.15), 2); railing(p, (-2.80, -.20), -1.0, .06, .98, .105); [p.box("#.035,.035,.038,.5,.4", (x - .10, x + .10), (-1.02, -.98), (.42, .46), .004, 1) for x in np.linspace(-2.5, -.5, 7)]
        if k == "g_window": [p.box("#.33,.34,.35,.45,.8", (x0, x1), (.05, .09), (z, z + .012), 0, 2) for z in np.arange(1.75, 2.55, .075)]; p.box("#.33,.34,.35,.45,.8", (x0 - .06, x1 + .06), (-.12, .10), (2.55, 2.82), .015)
    if k[0] == "g": [p.box("box_wall_granite_tile_03", a, (-.02, 0), (0, .62), .005, 3) for a in ([(-3, 0)] if not hole else [(-3, hole[0]), (hole[1], 0)])]
    return p
def plan(m, a, bevel, level):
    q, (z0, z1) = a; b = bmesh.new(); l, u = [[b.verts.new((x, y, z)) for x, y in q] for z in (z0, z1)]; n = len(q); b.faces.new(l[::-1]); b.faces.new(u); [b.faces.new((l[i], l[(i + 1) % n], u[(i + 1) % n], u[i])) for i in range(n)]; bmesh.ops.recalc_face_normals(b, faces=b.faces)
    if bevel and level == 0: bmesh.ops.bevel(b, geom=b.edges[:], offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.triangulate(b, faces=b.faces); t = np.array([[v.co[:] for v in f.verts] for f in b.faces]); b.free(); return t
PARTS = ("g_window", "g_double", "g_door", "large", "double", "small", "plain", "wall", "crown", "pier"); out = {}; mats = []
for i, f in enumerate(STYLES):
    for k in PARTS:
        p = f(k)
        for level in range(4):
            flat = [x for x in p.s if x[0] == "plan"]; q = Part(); q.s = [x for x in p.s if x[0] != "plan"]; g = q.mesh(level)
            for _, m, a, bevel, until in flat:
                if level < until: t = plan(m, a, bevel, level); g[m] = np.concatenate([g[m], t]) if m in g else t
            for m, t in g.items():
                if m not in mats: mats.append(m)
                out[f"n{i}_{k}|{level}|{mats.index(m)}"] = np.float32(t)
    print("front", i, f.__name__, {k: sum(len(v) for n, v in out.items() if n.startswith(f"n{i}_{k}|0")) for k in PARTS}, flush=True)
np.savez_compressed(sys.argv[sys.argv.index("--") + 1], mats=np.array(mats), **out)

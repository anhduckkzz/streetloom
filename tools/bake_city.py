"""Bakes the full city pack. Usage: bake_city.py ASSET_DIR OUT.lsp MAKEHUMAN_DATA_DIR
Mesh name prefixes tell the city builder where things go: box_ ground and walls, a?_ / f?_ facade modules, tower_ high-rise cladding,
w_ beside walls, k_ at the kerb, c_ cafe, p_ park, r_ roof, m_ mounted on walls, s_ shop signs, ts_ traffic signs, d_ decals, car_, ped_, tl_."""
from packlib import *
import glob, people
from PIL import Image, ImageDraw, ImageFont
NIGHT, DECAL = 256, 512
O, TOP = (0, 0, 0), (0, 2.8, 0)
rng = np.random.default_rng(11)
def tryout(f, *a, **k):
    try: return f(*a, **k)
    except Exception as e: print("SKIP", a[:2], type(e).__name__, str(e)[:120], flush=True)
def box():
    P, N, U, I = [], [], [], []
    for ax in range(3):
        for s in (-.5, .5):
            u, v = (ax + 1) % 3, (ax + 2) % 3; b = len(P)
            for a, c in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)):
                p = [0.] * 3; p[ax] = s; p[u] = a * np.sign(s); p[v] = c; P.append(p); n = [0.] * 3; n[ax] = np.sign(s); N.append(n); U.append((a + .5, c + .5))
            I += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return np.float32(P), np.float32(N), np.float32(U), np.uint32(I)
def bx(c, d): P, N, U, I = box(); return P * np.float32(d) + np.float32(c), N, U, I
def quad(p0, du, dv, flip=False):
    p0, du, dv = map(np.float32, (p0, du, dv)); P = np.stack([p0, p0 + du, p0 + du + dv, p0 + dv]); n = np.cross(du, dv); n /= np.linalg.norm(n); return P, np.tile(n, (4, 1)), np.float32([(0, 1), (1, 1), (1, 0), (0, 0)]), np.uint32([(0, 1, 2), (0, 2, 3)])
def cyl(c, r, h, axis=2, n=16):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); a = np.c_[np.cos(t), np.sin(t)]; P, N, I = [], [], []
    for z in (-h / 2, h / 2): P += [(*(q * r), z) for q in a]; N += [(*q, 0) for q in a]
    for j in range(n): k = (j + 1) % n; I += [(j, k, k + n), (j, k + n, j + n)]
    for z, s in ((-h / 2, -1), (h / 2, 1)):
        b = len(P); P += [(*(q * r), z) for q in a]; N += [(0, 0, s)] * n
        for j in range(1, n - 1): I.append((b, b + j, b + j + 1) if s > 0 else (b, b + j + 1, b + j))
    P, N = np.float32(P), np.float32(N); o = {0: [2, 0, 1], 1: [1, 2, 0], 2: [0, 1, 2]}[axis]; return P[:, o] + np.float32(c), N[:, o], np.zeros((len(P), 2), np.float32), np.uint32(I)

# ---------- ground, walls, towers ----------
info = json.load(open(f"{SRC}/textures.json"))
def metres(n): d = info.get(n, {}).get("dimensions") or [2000]; return max(d[0] / 1000., .5)
def surface(n, cls, size, flags=0, tint=(1, 1, 1), snap=False):
    m = metres(n); m = 128 / max(round(128 / m), 1) if snap else m; p = f"{SRC}/ph/textures/{n}/"
    arm = add_tex(n + "a", load(p + "arm.jpg"), "data", size // 2) if os.path.exists(p + "arm.jpg") else NOTEX
    return add_mat(f"{n}/{cls}/{flags}", cls, flags | WORLD_UV, tint, uv=1 / m, tex=(add_tex(n + "c", load(p + "Diffuse.jpg"), "color", size), add_tex(n + "n", load(p + "nor_gl.jpg"), "normal", size), arm))
def slab(prefix, n, *a, **k): m = surface(n, *a, **k); add_mesh(f"{prefix}{n}"[:31], [(0., [(m, *box())])])
for n in ("asphalt_02", "asphalt_01", "asphalt_03", "asphalt_04", "worn_asphalt", "clean_asphalt"): tryout(slab, "box_road_", n, "road", 2048 if n == "asphalt_02" else 1024, MACRO, (.62, .62, .64), snap=True)
for n in "concrete_pavement concrete_pavement_02 concrete_pavement_03 concrete_pavers concrete_pavers_02 concrete_pavers_03 pavement_01 pavement_02 pavement_03 pavement_04 pavement_05 pavement_06 herringbone_pavement herringbone_pavement_02 brick_pavement_02 brick_pavement_03 cobblestone_pavement".split(): tryout(slab, "box_walk_", n, "sidewalk", 1024, MACRO, snap=True)
for n in "leafy_grass sparse_grass grass_path_2 brown_mud_leaves_01 gravel_floor".split(): tryout(slab, "box_grass_", n, "terrain", 1024, MACRO, snap=True)
for n in "bitumen grey_roof_01 corrugated_iron roof_07 clay_roof_tiles".split(): tryout(slab, "box_roof_", n, "building", 1024)
WALL = [os.path.basename(p) for p in sorted(glob.glob(f"{SRC}/ph/textures/*")) if any(w in p.split("/")[-1] for w in ("wall", "brick", "plaster", "stucco", "concrete_panels", "concrete_slab", "facade", "cladding", "granite", "sandstone")) and not any(w in p for w in ("pavement", "floor"))]
for n in WALL: tryout(slab, "box_wall_", n, "building", 1024)
slab("box_kerb_", "concrete_wall_008", "sidewalk", 1024)
add_mesh("box_paint_white", [(0., [(add_mat("paint_white", "roadline", MACRO, (.72, .72, .69), .6, 0.), *box())])]); add_mesh("box_paint_yellow", [(0., [(add_mat("paint_yellow", "roadline", MACRO, (.62, .42, .05), .6, 0.), *box())])])
FLOORS = {"001": 24, "002": 24, "005": 24, "006": 24, "012": 60, "013": 60, "014": 60, "015": 60, "017": 45, "018": 13, "019": 13, "020": 13, "021": 36, "022": 36, "023": 24, "024": 36, "025": 36}
def acg(n, k): f = glob.glob(f"{SRC}/acg/{n}/*_{k}.*"); return cv2.cvtColor(cv2.imread(f[0]), cv2.COLOR_BGR2RGBA) if f else None
def facade_tex(n, size=1024):
    c, no, r, m, a, e = (acg(n, k) for k in ("Color", "NormalGL", "Roughness", "Metalness", "AmbientOcclusion", "Emission")); arm = np.full_like(c, 255); arm[..., 0] = 255 if a is None else a[..., 0]; arm[..., 1] = 128 if r is None else r[..., 0]; arm[..., 2] = 0 if m is None else m[..., 0]
    return add_tex(n + "c", c, "color", size), add_tex(n + "n", no, "normal", size), add_tex(n + "a", arm, "data", size // 2), NOTEX if e is None else add_tex(n + "e", e, "color", size)
for n in sorted(os.path.basename(p) for p in glob.glob(f"{SRC}/acg/Facade*") if os.path.isdir(p)):
    if n[6:9] in FLOORS and not n.endswith("C"):
        def tower(n): t = facade_tex(n); add_mesh("tower_" + n, [(0., [(add_mat(n, "building", WORLD_UV | NIGHT, uv=1 / FLOORS[n[6:9]], tex=t[:3], glow=t[3], emit=2.5), *box())])])
        tryout(tower, n)

# ---------- facade modules in several finishes ----------
apt, fac = Gltf(APT), Gltf(FAC)
def finish(n, scale):  # the module's wall texture coordinates span about `scale` metres per repeat
    p = f"{SRC}/ph/textures/{n}/"; return add_mat("finish/" + n, "building", 0, uv=scale / metres(n), tex=(add_tex(n + "C", load(p + "Diffuse.jpg"), "color", 2048), add_tex(n + "N", load(p + "nor_gl.jpg"), "normal", 2048), add_tex(n + "a", load(p + "arm.jpg"), "data", 512)))
def uv_metres(g, part, mat):
    for m, P, N, U, I in g.prims(part, only=(mat,)): return float(np.median(np.linalg.norm(P[I[:, 1]] - P[I[:, 0]], axis=1) / np.maximum(np.linalg.norm(U[I[:, 1]] - U[I[:, 0]], axis=1), 1e-6)))
cache = {}
def module(name, g, parts, wall, swap):
    if name.split("_", 1)[1] + g.name not in cache:
        ps = [(m, *geo) for part, at in parts for m, *geo in g.prims(part, at)]; cache[name.split("_", 1)[1] + g.name] = auto_lods(ps)
    key = "building"; lods = cache[name.split("_", 1)[1] + g.name]
    add_mesh(name, [(e, [((swap if m == wall and swap is not None else g.mat(m, key, 2048 if m == wall else 1024, TINT if g is apt and m == wall else 0)), *geo) for m, *geo in l]) for e, l in lods])
AP = {"g_window": ("large_01",), "g_double": ("double_01",), "large": ("large_02",), "double": ("double_02",), "small": ("small_02",), "plain": ("large_03",)}
FP = {"g_window": ("large_01",), "g_double": ("double_01",), "large": ("large_02",), "double": ("double_02",), "medium": ("medium_02",), "small": ("small_02",)}
ua, uf = uv_metres(apt, "wall_standard_standard_01", 4), uv_metres(fac, "wall_standard_standard_01", 4); print("wall texture scale", ua, uf)
def style(tag, g, P, swap, corn, door):
    for k, (v,) in P.items(): module(f"{tag}_{k}", g, [(f"wall_window_centered_{v}", O), (f"window_centered_{v}", O)] + ([(corn, TOP)] if k[0:2] == "g_" else []), 4, swap)
    module(f"{tag}_g_door", g, [("wall_door_centered_large_01", O), ("door_centered_large_01", O), ("dado_door_centered_large_01", O), (corn, TOP)], 4, swap); module(f"{tag}_wall", g, [("wall_standard_standard_01", O)], 4, swap)
    module(f"{tag}_crown", g, [("crown_standard_standard_01", O)], 4, swap); module(f"{tag}_pier", g, [("wall_pier_standard_01", O)], 4, swap)
for i, w in enumerate([None, "white_stucco", "red_bricks_04", "painted_brick", "yellow_plaster", "sandstone_brick_wall_01", "grey_plaster_03"]): tryout(style, f"a{i}", apt, AP, w and finish(w, ua), "cornice_standard_standard_01", 0)
for i, w in enumerate([None, "yellow_bricks", "dark_brick_wall", "whitewashed_brick", "brick_wall_10", "mixed_brick_wall"]): tryout(style, f"f{i}", fac, FP, w and finish(w, uf), "cornice01_standard_standard_01", 0)

# ---------- props ----------
def pick(g, m, cls, size):
    a = g.d["materials"][m]; n = a["name"].lower(); al = sorted(glob.glob(f"{g.dir}/*lpha.png")); mode = a.get("alphaMode", "OPAQUE")
    if mode != "OPAQUE" and al and not any(w in n for w in ("glass", "bulb")):
        f = next((x for x in al if os.path.basename(x)[:-10].strip("_") and os.path.basename(x)[:-10].strip("_").lower() in n), al[0]); return g.mat(m, cls, size, ALPHA | TWO_SIDED, alpha=f, cutoff=.5)
    if g.name == "street_lamp_01" and "glass" in n: return add_mat("lantern", cls, EMISSIVE | NIGHT, (.62, .46, .27), .25, 0., emit=5.)
    if "bulb" in n: return add_mat(f"{g.name}/{n}", cls, EMISSIVE | NIGHT, (1., .78, .5), .3, 0., emit=14.)
    return g.mat(m, cls, size, 0)
def props(prefix, model, cls="static", size=1024, split=None, limit=14000, scale=1., spin=0.):
    g = Gltf(model); ns = list(g.nodes); parts = {n: [(pick(g, m, cls, size), *geo) for m, *geo in g.prims(n, own_place=True)] for n in ns}
    ext = lambda ps: (np.min([q[1].min(0) for q in ps], 0), np.max([q[1].max(0) for q in ps], 0)); lo, hi = ext([q for p in parts.values() for q in p])
    if split is None: split = len(ns) > 1 and max(hi[:2] - lo[:2]) > 2.6
    groups = {n: p for n, p in parts.items() if (lambda e: max(e[1] - e[0]) > .12)(ext(p))} if split else {"": [q for p in parts.values() for q in p]}
    for i, (n, ps) in enumerate(list(groups.items())[:6]):
        lo, hi = ext(ps); o = np.float32([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]); c, s = np.cos(spin), np.sin(spin); R = np.float32([[c, s, 0], [-s, c, 0], [0, 0, 1]]); t = sum(len(q[4]) for q in ps)
        add_mesh((prefix + model.lower() + (f"_{i}" if split else ""))[:31], auto_lods([(m, (P - o) @ R * scale, N @ R, U, I) for m, P, N, U, I in ps], first=min(1., limit / t)))
for p, l in {"w_": "barrel_03 barrel_stove Barrel_01 Barrel_02 hand_truck metal_trash_can trashbag cardboard_box_01 propane_tank small_lpg_tank portable_generator metal_toolbox wooden_crate_01 wooden_crate_02 plastic_crate_01 plastic_crate_02 plastic_crate_03 wooden_barrels_01 wine_barrel_01 cement_bag compost_bags metal_jerrycan plastic_jerrycan wooden_ladder ladder_sectioned_01 wooden_bucket_01 plastic_container industrial_pastic_container wooden_military_crate old_military_crate vintage_suitcase Sofa_01 Television_01 television_02 old_tyre rusted_wheel_rim_01 worn_metal_rack steel_frame_shelves_01 utility_box_01 utility_box_02 potted_plant_01 potted_plant_02 potted_plant_04 planter_pot_clay wicker_basket_01 plastic_broom street_rat can_rusted WoodenTable_01 ArmChair_01 wheelchair_01 garden_gnome concrete_cat_statue",
             "k_": "fire_hydrant planter_box_01 planter_box_02 planter_box_03 WetFloorSign_01 standing_chalkboard_01 CoffeeCart_01 concrete_road_barrier concrete_road_barrier_02",
             "c_": "outdoor_table_chair_set_01 plastic_monobloc_chair_01 round_wooden_table_01 bar_chair_round_01 painted_wooden_bench metal_stool_01 SchoolChair_01",
             "p_": "wooden_picnic_table horse_statue_01 gothic_statue marble_bust_01 lion_head stone_fire_pit boulder_01 rock_07 rock_09",
             "r_": "modular_airduct_rectangular_01 modular_airduct_circular_01 modular_industrial_pipes_01 flood_lights exterior_aircon_unit",
             "m_": "security_camera_01 security_camera_02 security_light garden_hose_wall_mounted_01 power_box_01 industrial_wall_lamp industrial_wall_sconce industrial_caged_sconce fire_alarm korean_fire_extinguisher_01 rollershutter_door rollershutter_window_01 rollershutter_window_02 rollershutter_window_03 street_lamp_02 large_castle_door korean_public_payphone_01"}.items():
    for n in l.split(): tryout(props, p, n, "building" if p in "m_r_" else "static", 512 if p in ("m_", "c_") else 1024, scale=2.6 if n in ("marble_bust_01", "lion_head", "horse_statue_01") else .01 if "payphone" in n else 1.)
for n in "shrub_01 shrub_02 shrub_03 shrub_04 fern_02 anthurium_botany_01 calathea_orbifolia_01 pachira_aquatica_01 shrub_sorrel_01 weed_plant_02 nettle_plant periwinkle_plant tree_stump_01 dead_tree_trunk_02".split(): tryout(props, "p_", n, "vegetation", 512, limit=9000, scale=2.2 if n.startswith("shrub_0") else 1.)
tryout(props, "k_", "metal_trash_can", "static", 1024, split=False); tryout(props, "lamp_", "street_lamp_01", "pole", split=False, limit=18000); tryout(props, "pole_", "modular_electricity_poles", "pole", limit=16000); tryout(props, "manhole_", "water_manhole_cover", "road", split=False)
for n in ("modular_chainlink_fence", "large_iron_gate"): tryout(props, "fence_", n, "fence", 1024, limit=16000)
def bench():
    g = Gltf("modular_street_seating"); ps = [(g.mat(m, "static", 512), *geo) for n in ("crossbar", "legs_double", "legs_single", "back_support_r", "back_support_l", "arm_rest_01", "arm_rest_02", "seat", "seat_back") for m, *geo in g.prims(n, own_place=True)]; lo, hi = np.min([q[1].min(0) for q in ps], 0), np.max([q[1].max(0) for q in ps], 0); o = np.float32([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0]); add_mesh("k_bench", auto_lods([(m, P - o, N, U, I) for m, P, N, U, I in ps]))
bench()

# ---------- trees ----------
def tree(name, model, leaf_mats, k, crown_drop, counts, branch):
    g = Gltf(model); node = max(g.nodes, key=lambda n: sum(g.d["accessors"][p["indices"]]["count"] for p in g.d["meshes"][g.nodes[n]["mesh"]]["primitives"])); al = f"{SRC}/ph/leaves_alpha.png" if model == "jacaranda_tree" else sorted(glob.glob(f"{g.dir}/*lpha.png"))[0]
    wood, C, Q = [], [], []
    for m, P, N, U, I in g.prims(node):
        P = P * k
        if m not in leaf_mats: wood.append((g.mat(m, "vegetation", 1024), P, N, U, I)); continue
        leaf = g.mat(m, "vegetation", 1024, ALPHA | TWO_SIDED, alpha=al, cutoff=.5, rough=1., metal=0.); _, w = np.unique(np.round(P, 5), axis=0, return_inverse=True); w = w.reshape(-1); J = w[I.astype(np.int64)]
        nc, lab = connected_components(coo_matrix((np.ones(len(J) * 2), (np.r_[J[:, 0], J[:, 1]], np.r_[J[:, 1], J[:, 2]])), shape=(J.max() + 1,) * 2), False); lab = lab[w]; order = np.argsort(lab, kind="stable"); st = np.searchsorted(lab[order], np.arange(nc + 1)); crown = P.mean(0) - [0, 0, crown_drop]
        for f in np.random.default_rng(3).permutation(nc)[:counts[0][0]]:
            v = order[st[f]:st[f + 1]]
            if len(v) < 3: continue
            u, p = U[v], P[v]; X, *_ = np.linalg.lstsq(np.c_[u, np.ones(len(u))], p, rcond=None); lo, hi = u.min(0), u.max(0); q = np.float32([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]); C.append(np.c_[q, np.ones(4)] @ X); Q.append(q)
        total = nc
    C, Q = np.float32(C), np.float32(Q)
    def leaves(n):
        n = min(n, len(C)); s = min((total / n) ** .5 * .95, 9.); m = C[:n].mean(1, keepdims=True); p = ((C[:n] - m) * s + m).reshape(-1, 3); d = p - crown; d /= np.linalg.norm(d, axis=1, keepdims=True); b = np.arange(n, dtype=np.uint32)[:, None] * 4; return leaf, np.float32(p), np.float32(d), Q[:n].reshape(-1, 2), np.c_[b, b + 1, b + 2, b, b + 2, b + 3].reshape(-1, 3)
    out = []
    for (n, wd), err in zip(counts, (0., .02, .06, .16, .4)): out.append((err, [leaves(n)] + [(m, P, N, U, simplify(P, N, U, I, max(int(wd * f), 40), 1., sloppy=True)[0]) for (m, P, N, U, I), f in zip(wood, branch)]))
    add_mesh(name, out)
STEPS = ((26000, 32000), (9000, 9000), (3000, 2100), (900, 500), (250, 120))
tryout(tree, "tree_jacaranda", "jacaranda_tree", (2,), .4, 1.2, STEPS, (.8, .2)); tryout(tree, "tree_small", "tree_small_02", (1,), 1.35, .8, STEPS, (.6, .4))
def isl():
    g = Gltf("island_tree_02"); names = [m["name"] for m in g.d["materials"]]; print(names); tree("tree_island", "island_tree_02", tuple(i for i, n in enumerate(names) if "lea" in n.lower()), 1., 1., STEPS, (.5, .5, .3))
tryout(isl)

# ---------- signs, posters, awnings ----------
font = lambda s: ImageFont.truetype("DejaVuSans-Bold.ttf", s)
def art(w, h, bg): i = Image.new("RGBA", (w, h), bg); return i, ImageDraw.Draw(i)
def tex_mat(key, img, cls, **k): a = np.array(img.resize((512, 512), Image.LANCZOS)); return add_mat(key, cls, k.pop("flags", 0), rough=k.pop("rough", .5), metal=0., tex=(add_tex(key, a, "color", 512), NOTEX, NOTEX), **k)
SHOPS = "BLUE FINCH BOOKS|KITE COFFEE|NORTH PIER DELI|LUMEN OPTIK|PAPER MOON|OSTRA LAUNDRY|HARBOR CYCLE|TINY ANVIL|SOL BAKERY|MORROW & VALE|GREEN DOOR TEA|ATLAS REPAIR|VELVET RECORDS|SALT & CEDAR|LITTLE COMET TOYS|OAKHILL PHARMACY|RED LANTERN NOODLES|FERN & FOLD|QUARTZ JEWELERS|MAPLE STREET GYM|CLOUD NINE NAILS|IRON PAN GRILL|SUNDAY BARBER|HILLTOP FLORIST".split("|")
PAL = [(28, 60, 92), (120, 30, 34), (24, 78, 58), (226, 180, 60), (38, 38, 42), (212, 206, 190), (150, 80, 36), (70, 48, 96)]
for i, s in enumerate(SHOPS):
    c = PAL[i % 8]; ink = (245, 240, 225) if sum(c) < 380 else (30, 30, 34); im, d = art(1024, 256, c); f = 110
    while d.textlength(s, font(f)) > 930: f -= 4
    d.text((512, 128), s, ink, font(f), anchor="mm"); d.rectangle((14, 14, 1009, 241), outline=ink, width=6); m = tex_mat(f"shop{i}", im, "building", flags=NIGHT, emit=.0)
    add_mesh(f"s_{i:02d}", [(0., [(m, *quad((-1.45, -.12, 0), (2.9, 0, 0), (0, 0, .72))), (add_mat(f"signbox{i % 8}", "building", 0, tuple(srgb2lin(np.array(c) / 255.)), .5, 0.), *bx((0, -.055, .36), (2.9, .12, .72)))])])
for i in range(8):
    a, b = [(170, 40, 40), (40, 90, 60), (40, 60, 110), (200, 150, 40), (90, 90, 95), (150, 70, 40), (50, 110, 120), (120, 50, 90)][i], (235, 230, 215); im, d = art(512, 512, b); [d.rectangle((x, 0, x + 31, 511), fill=a) for x in range(0, 512, 64)]
    m = tex_mat(f"awning{i}", im, "building", flags=TWO_SIDED, rough=.9); t = quad((-1.5, -1.25, -.45), (3, 0, 0), (0, 1.2, .5)); v = quad((-1.5, -1.25, -.68), (3, 0, 0), (0, 0, .23)); add_mesh(f"aw_{i}", [(0., [(m, *t), (m, *v)])])
WORDS = ["NIGHT\nMARKET", "RIVER\nJAZZ", "OPEN\nSTUDIO", "SLOW\nFOOD", "CITY\nRUN 10K", "MOON\nCINEMA", "PLANT\nSWAP", "BIKE\nWEEK", "LOST CAT", "ART FAIR", "TRAMWAY\nDAYS", "WINTER\nCHOIR"]
for i, s in enumerate(WORDS):
    im, d = art(512, 720, PAL[(i * 3 + 1) % 8]); [d.ellipse((*(q := rng.integers(-80, 480, 2)), *(q + rng.integers(120, 360))), fill=tuple(int(v) for v in rng.integers(40, 235, 3)) + (255,)) for _ in range(5)]; d.multiline_text((256, 560), s, (250, 248, 240), font(84 if max(map(len, s.split("\n"))) < 8 else 62), anchor="mm", align="center", stroke_width=5, stroke_fill=(20, 20, 24))
    m = tex_mat(f"poster{i}", im, "building", rough=.7); add_mesh(f"m_poster_{i:02d}", [(0., [(m, *quad((-.5, -.012, 0), (1, 0, 0), (0, 0, 1.4)))])])
    if i < 6: st = add_mat("steel", "static", 0, (.25, .26, .27), .45, .8); m2 = tex_mat(f"poster{i}", im, "building"); add_mesh(f"k_adboard_{i}", [(0., [(m2, *quad((-.62, -.09, .45), (1.24, 0, 0), (0, 0, 1.75))), (m2, *quad((.62, .09, .45), (-1.24, 0, 0), (0, 0, 1.75))), (st, *bx((0, 0, 1.3), (1.36, .17, 1.9))), (st, *bx((0, 0, .2), (.9, .12, .4)))])])
def sign(name, draw, shape):
    im, d = art(512, 512, (0, 0, 0, 0)); draw(d); m = tex_mat("ts_" + name, im, "sign", flags=ALPHA | TWO_SIDED, cutoff=.5, rough=.35); st = add_mat("signpole", "pole", 0, (.35, .36, .37), .4, .8); add_mesh("ts_" + name, [(0., [(m, *quad((-.36, -.045, 2.1), (.72, 0, 0), (0, 0, .72))), (st, *cyl((0, 0, 1.4), .032, 2.8, n=8))])])
R, Wh, K, B = (190, 24, 28), (245, 245, 242), (22, 22, 24), (22, 76, 160); oc = lambda r: [(256 + r * np.cos(a), 256 + r * np.sin(a)) for a in np.pi / 8 + np.arange(8) * np.pi / 4]
sign("stop", lambda d: (d.polygon(oc(250), Wh), d.polygon(oc(232), R), d.text((256, 256), "STOP", Wh, font(140), anchor="mm")), 0)
for v in (30, 40, 50): sign(f"limit{v}", lambda d: (d.ellipse((8, 8, 504, 504), R), d.ellipse((62, 62, 450, 450), Wh), d.text((256, 256), str(v), K, font(210), anchor="mm")), 0)
sign("noentry", lambda d: (d.ellipse((8, 8, 504, 504), R), d.rectangle((96, 210, 416, 302), Wh)), 0); sign("yield", lambda d: (d.polygon([(6, 40), (506, 40), (256, 480)], R), d.polygon([(92, 90), (420, 90), (256, 378)], Wh)), 0)
sign("parking", lambda d: (d.rounded_rectangle((8, 8, 504, 504), 40, B), d.text((256, 262), "P", Wh, font(360), anchor="mm")), 0); sign("oneway", lambda d: (d.rounded_rectangle((8, 130, 504, 382), 24, B), d.polygon([(70, 226), (330, 226), (330, 170), (450, 256), (330, 342), (330, 286), (70, 286)], Wh)), 0)
sign("crossing", lambda d: (d.rounded_rectangle((8, 8, 504, 504), 40, B), d.polygon([(256, 50), (470, 440), (42, 440)], Wh), d.ellipse((232, 130, 280, 178), K), d.line([(256, 178), (256, 300), (200, 410)], K, 26), d.line([(256, 300), (316, 410)], K, 26), d.line([(200, 240), (312, 240)], K, 22)), 0)
sign("noparking", lambda d: (d.ellipse((8, 8, 504, 504), R), d.ellipse((58, 58, 454, 454), B), d.line([(100, 100), (412, 412)], R, 46)), 0)

# ---------- traffic lights ----------
def light(name, on):
    st = add_mat("tl_steel", "pole", 0, (.05, .055, .06), .5, .6); bk = add_mat("tl_box", "light", 0, (.02, .02, .02), .55, 0.); ps = [(st, *cyl((0, 0, 2.9), .075, 5.8, n=12)), (st, *cyl((0, 2.6, 5.6), .05, 5.2, axis=1, n=10)), (st, *cyl((0, 0, .15), .16, .3, n=12))]
    # Pack::signals in src/pack.rs gives the lenses their real size and colours when the pack is opened.
    for y, z in ((0, 3.2), (4.9, 5.35)):
        ps.append((bk, *bx((-.17, y, z), (.2, .36, 1.05)))); ps.append((bk, *bx((-.09, y, z), (.02, .52, 1.2))))
        for c, dz in (("r", .33), ("y", 0.), ("g", -.33)):
            col = dict(r=(1., .004, .002), y=(1., .36, .001), g=(.002, .85, .10))[c]; lit = c == on; m = add_mat(f"lamp_{c}{lit}", "light", EMISSIVE if lit else 0, col if lit else tuple(.09 * x + .005 for x in col), .3, 0., emit=2.4 if lit else 0.); ps.append((m, *cyl((-.275, y, z + dz), .105, .02, axis=0, n=20))); ps.append((bk, *bx((-.33, y, z + dz + .115), (.14, .24, .015))))
    add_mesh(name, [(0., ps)])
for c in "ryg": light("tl_" + c, c)

# ---------- vehicles ----------
# Only their names and boxes: the engine puts the cars of tools/cars.py (src/cars.bin) in their places, which must follow each other here.
import cars
for n in cars.ORDER: lo, e = map(np.float64, cars.SIZE[n]); add_mesh("car_" + n, [(0., [(add_mat("vplate", "car", 0, (.5, .5, .5), .5, 0.), *bx(tuple(lo + e / 2), tuple(e)))])])
def cover(): g = Gltf("covered_car"); ps = [(g.mat(m, "car", 1024), *geo) for n in g.nodes for m, *geo in g.prims(n, own_place=True)]; R = np.float32([[0, -1, 0], [1, 0, 0], [0, 0, 1]]); add_mesh("parked_covered", auto_lods([(m, P @ R, N @ R, U, I) for m, P, N, U, I in ps]))
cover()

# ---------- people ----------
SKIN = dict(caucasian=(.55, .33, .23), asian=(.52, .33, .21), african=(.13, .07, .045)); CLOTH = "denim_fabric denmin_fabric_02 cotton_jersey wool_boucle fabric_pattern_05 fabric_leather_02 dirty_carpet".split()
cloth = [c for c in CLOTH if os.path.exists(f"{SRC}/ph/textures/{c}/Diffuse.jpg")]; print("cloth", cloth)
def fabric(n, tint): p = f"{SRC}/ph/textures/{n}/"; return add_mat(f"cloth/{n}/{tint}", "person", 0, tint, uv=1.5, tex=(add_tex(n + "c", load(p + "Diffuse.jpg"), "color", 512), add_tex(n + "n", load(p + "nor_gl.jpg"), "normal", 512), NOTEX), rough=.9, metal=0.)
TOPS = [(.9, .9, .9), (.8, .25, .2), (.3, .45, .8), (1.3, 1.2, 1.), (.35, .6, .4), (1.2, .8, .3), (.35, .35, .4), (.8, .5, .7)]; HAIR = [(.05, .03, .02), (.012, .01, .01), (.012, .01, .01), (.2, .11, .045), (.012, .01, .01), (.02, .012, .01), (.35, .34, .33), (.3, .29, .28)]
for i, k, parts in people.characters(sys.argv[3]):
    race = people.CAST[i][0]; mats = dict(skin=add_mat("skin" + race, "person", 0, SKIN[race], .5, 0.), shoes=add_mat("shoes", "person", 0, (.03, .028, .026), .45, 0.), hair=add_mat(f"hair{i}", "person", TWO_SIDED, HAIR[i], .6, 0.), eyes=add_mat("eyes", "person", 0, (.5, .48, .45), .2, 0.), trousers=fabric(cloth[i % 2], (1., 1., 1.) if i % 3 else (.5, .5, .55)), shirt=fabric(cloth[2 + i % (len(cloth) - 2)], TOPS[i]))
    add_mesh(f"ped_{i}_{k}", auto_lods([(mats[n], P, N, U, F) for n, P, N, U, F in parts], ratios=(1, .3, .08, .02), first=.55))

# ---------- decals ----------
def decal(name, rgba, size, rough=.8, tint=(1, 1, 1), metal=0.): m = add_mat("decal/" + name, "road", DECAL, tint, rough, metal, tex=(add_tex("decal_" + name, rgba, "color", size), NOTEX, NOTEX)); add_mesh("d_" + name, [(0., [(m, *quad((-.5, -.5, 0), (1, 0, 0), (0, 1, 0)))])])
def acg_decal(n, prefix, size):
    c, o = acg(n, "Color"), acg(n, "Opacity")
    if o is None: return
    c[..., 3] = o[..., 0]; decal(prefix + n.lower(), c, size, .55 if "Road" in n else .8)
ids = [os.path.basename(p) for p in sorted(glob.glob(f"{SRC}/acg/*")) if os.path.isdir(p)]
for n in ids:
    if n.startswith("Leaking"): tryout(acg_decal, n, "leak_", 512)
    elif n.startswith("Manhole"): tryout(acg_decal, n, "manhole_", 512)
    elif n.startswith("Tire"): tryout(acg_decal, n, "tyre_", 1024)
    elif n[:9] == "RoadLines" and n[9:12] in ("010", "011", "012", "013", "014", "015", "016", "028", "029", "030", "031", "032", "033", "034", "035"): tryout(acg_decal, n, "mark_", 512)
def noise(n, oct=5, seed=0):
    r = np.random.default_rng(seed); o = np.zeros((n, n), np.float32)
    for k in range(oct): g = 4 << k; o += cv2.resize(r.random((g + 1, g + 1)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) / 2 ** k
    return (o - o.min()) / np.ptp(o)
def rgba(col, a): i = np.zeros((*a.shape, 4), np.uint8); i[..., :3] = np.clip(col, 0, 255); i[..., 3] = np.clip(a * 255, 0, 255); return i
yy, xx = np.mgrid[0:512, 0:512] / 511. - .5
for i in range(6):
    n = noise(512, 6, i); e = np.maximum(np.abs(xx), np.abs(yy)) + (n - .5) * .05; decal(f"patch_{i}", rgba(np.stack([34 + 26 * noise(512, 7, 50 + i)] * 3, -1), np.clip((.44 - e) * 60, 0, .93)), 512, .85)
    r = np.hypot(xx, yy) + (noise(512, 4, 20 + i) - .5) * .5; decal(f"oil_{i}", rgba(np.full((512, 512, 3), 12), np.clip((.3 - r) * 4, 0, .75) * (.5 + .5 * n)), 256, .25)
    im = np.zeros((1024, 1024), np.uint8); q = np.random.default_rng(70 + i)
    for _ in range(3):
        p = q.uniform(100, 900, 2); a = q.uniform(0, 6.3)
        for _ in range(90):
            a += q.normal(0, .35); t = p + 14 * np.array([np.cos(a), np.sin(a)]); cv2.line(im, tuple(int(v) for v in p), tuple(int(v) for v in t), 255, int(q.integers(2, 6)), cv2.LINE_AA)
            if q.random() < .05:
                b, z = p.copy(), a + q.choice([-1, 1])
                for s_ in range(16):
                    c = b + 11 * np.array([np.cos(z + s_ * .05), np.sin(z + s_ * .05)]); cv2.line(im, tuple(int(v) for v in b), tuple(int(v) for v in c), 230, 2, cv2.LINE_AA); b = c
            p = t
    decal(f"crack_{i}", rgba(np.full((1024, 1024, 3), 10), im / 255. * .85), 1024, .95)
for i in range(4):  # skid marks: two dark strips with a bend
    q = np.random.default_rng(300 + i); t = (yy + .5); bend = q.uniform(-.12, .12) * t ** 2; a = np.zeros_like(xx)
    for x0 in (-.2, .2): a = np.maximum(a, np.clip((.045 - np.abs(xx - x0 - bend)) * 60, 0, 1) * (.55 + .45 * np.cos((xx - x0 - bend) * 260)))
    decal(f"tyre_{i}", rgba(np.full((512, 512, 3), 14), a * np.clip(t * 5, 0, 1) * np.clip((1 - t) * 3, 0, 1) * (.35 + .5 * noise(512, 6, 90 + i))), 512, .7)
for i in range(14):
    q = np.random.default_rng(200 + i); im, d = art(1024, 512, (0, 0, 0, 0)); c = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[q.integers(0, 180), 200, 235]]]), cv2.COLOR_HSV2RGB)[0, 0]); s = "".join(q.choice(list("KRZOVEMASNTI"), q.integers(3, 6)))
    for j, ch in enumerate(s): t = Image.new("RGBA", (420, 420)); ImageDraw.Draw(t).text((210, 210), ch, c + (255,), font(int(q.integers(230, 300))), anchor="mm", stroke_width=16, stroke_fill=(15, 15, 18, 255)); t = t.rotate(float(q.uniform(-22, 22))); im.alpha_composite(t, (int(j * 860 / len(s)), int(q.integers(10, 80))))
    a = np.array(im); a = cv2.GaussianBlur(a, (0, 0), 1.6); a[..., 3] = (a[..., 3] * (.75 + .25 * noise(1024, 5, i)[:512])).astype(np.uint8); decal(f"graffiti_{i:02d}", cv2.resize(a, (1024, 1024)), 512, .7)

# ---------- skies: 0 clear, 1 clear low sun, 2 overcast, 3 sunset, 4 mist, 5 night ----------
S = f"{SRC}/ph/"
for f, l in (("sky.hdr", 1.), ("kloofendal_43d_clear_puresky.hdr", 1.), ("kloofendal_overcast_puresky.hdr", .5), ("industrial_sunset_puresky.hdr", .42), ("kloofendal_misty_morning_puresky.hdr", .45), ("qwantani_night_puresky.hdr", .011)): add_sky(S + f, l, grey=.65 if "night" in f else 0.)
write_pack()
from collections import Counter; print(Counter(n.split("_")[0] for n, _ in meshes))
json.dump([n for n, _ in meshes], open(OUT + ".names.json", "w"))

"""Downloads the larger CC0 set for the city: Poly Haven models, textures and skies, ambientCG facades and decals.
Run in the asset folder, after fetch_assets.py. Every Poly Haven file is checked against its published MD5."""
import json, os, hashlib, subprocess, zipfile, concurrent.futures as cf
UA = "streetloom-dev"
MODELS = """barrel_03 barrel_stove Barrel_01 Barrel_02 concrete_road_barrier_02 hand_truck modular_airduct_circular_01 modular_airduct_rectangular_01 modular_chainlink_fence modular_electric_cables modular_electricity_poles
modular_metal_gutter modular_pipes modular_industrial_pipes_01 rollershutter_window_01 rollershutter_window_02 rollershutter_window_03 rusted_wheel_rim_01 security_camera_01 security_camera_02 security_light street_lamp_02 street_rat
large_iron_gate large_castle_door outdoor_table_chair_set_01 painted_wooden_bench potted_plant_01 potted_plant_02 potted_plant_04 shrub_01 shrub_02 shrub_04 WetFloorSign_01 propane_tank small_lpg_tank portable_generator metal_toolbox
wooden_crate_01 wooden_crate_02 plastic_crate_01 plastic_crate_02 plastic_crate_03 planter_box_01 planter_box_02 planter_box_03 planter_pot_clay wooden_picnic_table standing_chalkboard_01 plastic_monobloc_chair_01 round_wooden_table_01
bar_chair_round_01 wicker_basket_01 wine_barrel_01 wooden_barrels_01 korean_public_payphone_01 CoffeeCart_01 horse_statue_01 gothic_statue marble_bust_01 lion_head concrete_cat_statue garden_gnome stone_fire_pit cement_bag compost_bags
metal_jerrycan plastic_jerrycan tire_pump wooden_ladder wooden_ladder_02 ladder_sectioned_01 garden_hose_wall_mounted_01 power_box_01 industrial_wall_lamp industrial_wall_sconce industrial_caged_sconce flood_lights korean_fire_extinguisher_01
fire_alarm wooden_bucket_01 plastic_container industrial_pastic_container wooden_military_crate old_military_crate vintage_suitcase Sofa_01 Television_01 television_02 cardboard_box_01 plastic_broom dustpan can_rusted overhead_crane
tree_stump_01 fern_02 anthurium_botany_01 calathea_orbifolia_01 pachira_aquatica_01 shrub_sorrel_01 weed_plant_02 nettle_plant periwinkle_plant boulder_01 rock_07 rock_09 rock_face_01 worn_metal_rack steel_frame_shelves_01 WoodenTable_01
SchoolChair_01 metal_stool_01 ArmChair_01 wheelchair_01 old_tyre rollershutter_door cardboard_box_01 tree_small_02 island_tree_02 quiver_tree_02 dead_tree_trunk_02 utility_box_01""".split()
WALLS = """brick_4 brick_wall_001 brick_wall_003 brick_wall_005 brick_wall_02 brick_wall_04 brick_wall_07 brick_wall_08 brick_wall_09 brick_wall_10 brick_wall_11 brick_wall_12 brick_wall_13 castle_brick_02_red castle_brick_02_white church_bricks_02
dark_brick_wall factory_brick large_red_bricks mixed_brick_wall painted_brick painted_worn_brick patterned_brick_wall patterned_brick_wall_02 red_brick_03 red_bricks_02 red_bricks_04 white_bricks whitewashed_brick yellow_brick yellow_bricks
beige_wall_001 beige_wall_002 blue_plaster_wall blue_plaster_weathered clay_plaster damaged_plaster grey_plaster grey_plaster_03 painted_plaster_wall patterned_plaster_wall plastered_wall plastered_wall_02 plastered_wall_03 plastered_wall_04 plastered_wall_05
red_plaster_weathered white_rough_plaster white_stucco white_stucco_02 yellow_plaster yellow_plaster_02 worn_plaster_wall concrete_wall_001 concrete_wall_003 concrete_wall_004 concrete_wall_005 concrete_wall_006 concrete_wall_007 concrete_wall_009
concrete_panels concrete_slab_wall concrete_slab_wall_02 precast_concrete_wall ribbed_concrete_wall patterned_concrete_wall granite_wall granite_tile_03 rectangular_facade_tiles rectangular_facade_tiles_02 exterior_wall_cladding exterior_wall_cladding_02
square_tiled_wall sandstone_brick_wall_01 white_sandstone_bricks stone_block_wall stone_tile_wall""".split()
GROUND = """asphalt_01 asphalt_03 asphalt_04 asphalt_05 asphalt_06 asphalt_07 worn_asphalt road_damaged_clean concrete_pavement_02 concrete_pavement_03 concrete_pavers concrete_pavers_02 concrete_pavers_03 pavement_01 pavement_02 pavement_04 pavement_05 pavement_06
herringbone_pavement herringbone_pavement_02 brick_pavement_02 brick_pavement_03 cobblestone_pavement cobblestone_floor_08 granite_tile_03 grass_path_2 sparse_grass grass_ground brown_mud_leaves_01 gravel_floor corrugated_iron grey_roof_01 clay_roof_tiles
roof_07 rusty_metal_02 blue_metal_plate painted_metal_shutter metal_grate_rusty denim_fabric denmin_fabric_02 cotton_jersey wool_boucle fabric_pattern_05 fabric_leather_02 dirty_carpet""".split()
SKIES = {"kloofendal_overcast_puresky": "2k", "industrial_sunset_puresky": "2k", "qwantani_night_puresky": "2k", "kloofendal_43d_clear_puresky": "2k", "kloofendal_misty_morning_puresky": "2k"}
def get(u): return json.loads(subprocess.run(["curl", "-sf", "--retry", "3", "-A", UA, u], capture_output=True, check=True).stdout)
def dl(job):
    url, path, md5 = job
    ok = lambda: os.path.exists(path) and (md5 is None or hashlib.md5(open(path, "rb").read()).hexdigest() == md5)
    if not ok():
        os.makedirs(os.path.dirname(path), exist_ok=True); subprocess.run(["curl", "-sfL", "--retry", "4", "-A", UA, "-o", path + ".part", url], check=True); os.replace(path + ".part", path)
        if not ok(): raise RuntimeError("bad checksum: " + path)
    return os.path.getsize(path)
def ph(k, kind):
    try: f = get(f"https://api.polyhaven.com/files/{k}")
    except Exception: print("skip", k); return []
    if kind == "model":
        r = "1k" if "1k" in f["gltf"] else min(f["gltf"]); g = f["gltf"][r]["gltf"]; d = f"ph/models/{k}"; out = [(g["url"], f"{d}/{k}.gltf", g["md5"])] + [(i["url"], os.path.join(d, os.path.normpath("/" + p)[1:]), i["md5"]) for p, i in g["include"].items()]
        for a in [a for a in f if a.lower().endswith("alpha")]: i = f[a]["1k"]["png"]; out.append((i["url"], f"{d}/{a}.png", i["md5"]))
        return out
    if kind == "sky": i = f["hdri"][SKIES[k]]["hdr"]; return [(i["url"], f"ph/{k}.hdr", i["md5"])]
    return [(f[m]["1k" if kind == "ground" else "2k"]["jpg"]["url"], f"ph/textures/{k}/{m}.jpg", f[m]["1k" if kind == "ground" else "2k"]["jpg"]["md5"]) for m in ("Diffuse", "nor_gl", "arm") if m in f]
json.dump(get("https://api.polyhaven.com/assets?t=textures"), open("textures.json", "w"))  # bake_city.py reads the real size of every texture here
jobs = []
with cf.ThreadPoolExecutor(8) as ex:
    for r in ex.map(lambda a: ph(*a), [(k, "model") for k in dict.fromkeys(MODELS)] + [(k, "wall") for k in dict.fromkeys(WALLS)] + [(k, "ground") for k in dict.fromkeys(GROUND) if k not in WALLS] + [(k, "sky") for k in SKIES]): jobs += r
A = "https://ambientcg.com/api/v2/full_json?limit=100&include=downloadData,dimensionsData,mapData&type="
meta = {}
for q in ("Material&q=facade", "Decal", "Decal&offset=100"):
    for a in get(A + q)["foundAssets"]:
        n = a["assetId"]
        if not n.startswith(("Facade", "Leaking", "RoadLines", "Manhole", "TireTracks", "Door")): continue
        res = "1K-PNG" if a["dataType"] == "Decal" else "1K-JPG"; z = [z for f in a["downloadFolders"].values() for t in f["downloadFiletypeCategories"].values() for z in t["downloads"] if z["attribute"] == res]
        if z: jobs.append((z[0]["downloadLink"], f"acg/{n}.zip", None)); meta[n] = {k: a.get(k) for k in ("dimensionX", "dimensionY", "maps", "dataType", "tags")}
os.makedirs("acg", exist_ok=True); json.dump(meta, open("acg/meta.json", "w"))
with cf.ThreadPoolExecutor(8) as ex: s = list(ex.map(dl, jobs))
for n in meta:
    if not os.path.isdir(f"acg/{n}"):
        with zipfile.ZipFile(f"acg/{n}.zip") as z: z.extractall(f"acg/{n}", [m for m in z.namelist() if m.lower().endswith((".png", ".jpg")) and "/" not in m and ".." not in m])
print(len(s), "files", round(sum(s) / 1e6), "MB")

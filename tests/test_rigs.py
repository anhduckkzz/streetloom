"""The sensors of known datasets against what is published about them. The last tests need a GPU with ray tracing."""
import numpy as np, pytest
import streetloom

# cameras, LiDARs, radars, directions of the cameras (left positive), full horizontal view in degrees without distortion, lowest and highest camera
WANT = {
    "nuplan": (8, 5, 0, [0, 55, -55, 112, -112, 141, -141, 180], [64] * 8, (1.73, 1.87)),
    "argoverse2": (9, 2, 0, [0, 45, -45, 99, -99, 153, -153, 0, 0], [47] + [63] * 8, (1.44, 1.77)),
    "waymo": (5, 5, 0, [0, 45, -45, 90, -90], [50] * 5, (2.11, 2.12)),
    "ncore": (7, 1, 5, [0, 0, 67, -67, 153, -151, 180], [120, 30, 120, 120, 70, 70, 30], (.80, 1.44)),
    "nuscenes": (6, 1, 5, [0, 56, -56, 110, -110, 180], [65] * 5 + [90], (1.49, 1.60)),
    "kitti360": (4, 2, 0, [0, 0, 90, -90], [104, 104, 193, 192], (1.54, 1.98)),
    "pandaset": (6, 2, 0, [0, 58, -58, 90, -90, 180], [52] + [92] * 5, (1.80, 2.08)),
    "pccr_r1": (8, 1, 0, [0, 43, -41, 90, -90, 135, -135, 180], [65] * 8, (.64, 1.4)),
    "pccr_r9": (7, 1, 0, [0, 0, 65, -67.5, 140.5, -142.5, 180], [120] + [75] * 6, (1.2, 3.34))}
def off(a, b): return abs((a - b + 180) % 360 - 180)
def settled(name, scale=1.): return [streetloom.cameras.settle(c, 1, 1) for c in streetloom.rig(name, scale)["cameras"]]

def bend(c, a):
    """Distance from the centre, in focal lengths, of a ray that is a radians off the axis. Written out here again, so that the lenses of the package are held against something."""
    t = a if c["lens"] == "kannala_brandt" else np.tan(a); k = c["k"] if c["lens"] != "pinhole" else (); return t * (1 + sum(v * t ** (2 * i + 2) for i, v in enumerate(k)))
def unbend(c, r):
    a = np.linspace(0, 1.7 if c["lens"] == "kannala_brandt" else 1.2, 20001); q = bend(c, a); n = int(np.argmax(np.diff(q) <= 0)) + 1 if (np.diff(q) <= 0).any() else len(q); return np.interp(r, q[:n], a[:n]), np.asarray(r) < q[n - 1]
def turn(yaw, pitch, roll):
    """Right, down and forward of a camera in columns, on the car (x forward, y left, z up)."""
    a, b, c = np.radians([yaw, pitch, roll]); f = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]); r = np.array([np.sin(a), -np.cos(a), 0]); u = np.cross(r, f); return np.stack([np.cos(c) * r - np.sin(c) * u, -np.cos(c) * u - np.sin(c) * r, f], 1)

def test_all_are_there(): assert set(streetloom.RIGS) == set(WANT)
@pytest.mark.parametrize("name", WANT)
def test_layout_is_the_published_one(name):
    r = streetloom.rig(name); cams, lidars, radars, yaw, view, (low, high) = WANT[name]; c = settled(name); assert (len(c), len(r["lidar"]), len(r["radar"] or [])) == (cams, lidars, radars)
    for k, y, v in zip(c, yaw, view):
        edge = np.array([k["center"][0], k["width"] - k["center"][0]]) / k["focal"][0]; wide = np.degrees((unbend(k, edge)[0] if k["lens"] == "kannala_brandt" else np.arctan(edge)).sum())
        assert off(k["yaw"], y) < 5.5 and abs(wide - v) < 3 and low - .02 <= k["z"] <= high + .02 and abs(k["pitch"]) < 6 and abs(k["roll"]) < 2, (k["label"], wide)
    for kind in ("cameras", "lidar", "radar"): names = [k["label"] for k in r[kind] or []]; assert len(set(names)) == len(names)
    for k in c + r["lidar"] + (r["radar"] or []):       # left ones are on the left; nothing is far from the car
        n = k["label"].lower(); assert abs(k["x"]) < 5 and abs(k["y"]) < 2 and .3 < k["z"] < 4.5
        if "left" in n: assert k["y"] > 0
        if "right" in n: assert k["y"] < 0
@pytest.mark.parametrize("name", WANT)
def test_scaling_keeps_the_view(name):
    p = np.random.default_rng(1).normal(size=(4000, 3)) * [30, 30, 5]
    for a, b in zip(settled(name), settled(name, .37)):
        s = np.array([b["width"] / a["width"], b["height"] / a["height"]]); assert np.abs(s - .37).max() < .005; (u, i), (v, j) = streetloom.project(a, p), streetloom.project(b, p); assert (i == j).mean() > .998 and np.abs(u * s - v)[i & j].max() < .6
def test_wrong_names_are_told():
    with pytest.raises(ValueError, match="nuscenes"): streetloom.rig("nuscene")
    with pytest.raises(ValueError, match="scale"): streetloom.rig("waymo", 0)

# Points on the road or beside it, in metres from the road under the rear axle, and the pixel where the published matrices of a real car put them: rotation (rows: right, down, forward of the camera), place, focal length, centre. Two cameras each
PUBLISHED = {
    "nuscenes": [("CAM_FRONT", (.4998015, -.5030317, .4997799, -.4973885), (1.70079119, .01594563, 1.51095764), 1266.4172, (816.2670, 491.5071)), ("CAM_FRONT_LEFT", (.6757265, -.6736266, .2121400, -.2112282), (1.5238781, .4946313, 1.5093282), 1272.5979, (826.6155, 479.7517))],
    "argoverse2": [("ring_front_center", (.501645, -.498620, .501070, -.498657), (1.635018, .002676, 1.697967), 1776.041, (777.991, 1013.524)), ("ring_rear_left", (.601889, -.603460, -.369956, .369727), (1.090193, .126106, 1.718716), 1683.943, (1029.044, 765.769))],
    "nuplan": [("CAM_F0", (-.49217983, .50922187, -.50333057, .49508629), (1.6701001, -.0258750, 1.8696235), 1545., (960, 560)), ("CAM_L0", (-.67001838, .67935366, -.20791503, .21523317), (1.6463542, .1433693, 1.8684686), 1545., (960, 560))]}
@pytest.mark.parametrize("name", PUBLISHED)
def test_places_land_on_the_published_pixel(name):
    cams = {c["label"]: c for c in settled(name)}
    for label, (w, x, y, z), at, f, mid in PUBLISHED[name]:
        n = np.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        c = cams[label]; q = np.random.default_rng(2).uniform([-.45, -.25, 1], [.45, .25, 1], (500, 3)) * np.linspace(5, 60, 500)[:, None]; p = q @ R.T + at; r = np.hypot(q[:, 0], q[:, 1]) / q[:, 2]; b = bend(c, np.arctan(r)) / r
        have, seen = streetloom.project(c, p + [streetloom.rigs.AXLE, 0, 0]); want = q[:, :2] / q[:, 2:] * b[:, None] * f + mid; assert seen.mean() > .6 and np.abs(have - want)[seen].max() < 1.5, (label, np.abs(have - want)[seen].max())
@pytest.mark.parametrize("name", ["nuplan", "waymo", "ncore", "kitti360", "pandaset"])
def test_pictures_show_places_where_the_rig_says(name):
    """Every camera must see the scene where six plain cameras in the middle of the car see it: its depth, put back into the world with the numbers of the table and the formulas above, lies on theirs."""
    views = [(0, 0), (90, 0), (180, 0), (-90, 0), (0, -90), (0, 90)]; plain = [dict(x=.3, y=0., z=3.2, yaw=y, pitch=p, fov=92, width=640, height=640, label=f"plain{i}") for i, (y, p) in enumerate(views)]; f = 320 / np.tan(np.radians(46))
    env = streetloom.make(cameras=plain + streetloom.rig(name, .2)["cameras"], outputs=("depth",), device="cpu", auto_reset=False); env.reset(seed=4); [env.step(images=False) for _ in range(30)]; o = env.step()[0]["depth"]; pick = lambda i: np.array(o[i][0] if isinstance(o, list) else o[0, i]).squeeze(); ref = [pick(i) for i in range(6)]
    for i, c in enumerate(streetloom.cameras.settle(k, 1, 1) for k in streetloom.rig(name, .2)["cameras"]):
        z = pick(6 + i); u, v = np.meshgrid(np.arange(z.shape[1]) + .5, np.arange(z.shape[0]) + .5); x, y = (u - c["center"][0]) / c["focal"][0], (v - c["center"][1]) / c["focal"][1]; r = np.maximum(np.hypot(x, y), 1e-9); a, ok = unbend(c, r); ray = np.stack([x / r * np.sin(a), y / r * np.sin(a), np.cos(a)], -1)
        q = (ray * (z if env.camera_list[6 + i]["kind"] else z / np.maximum(ray[..., 2], 1e-6))[..., None])[ok & (z > .5) & (z < 30)]; q = q[np.random.default_rng(0).permutation(len(q))[:12000]]
        def fits(turned=(0, 0, 0), moved=(0, 0, 0)):
            p = q @ turn(*np.add([c["yaw"], c["pitch"], c["roll"]], turned)).T + [c["x"], c["y"], c["z"]] + moved - [.3, 0, 3.2]; near = np.zeros(len(p), bool)
            for (yaw, pitch), d in zip(views, ref):
                e = p @ turn(yaw, pitch, 0); k = np.flatnonzero((e[:, 2] > .2) & (np.abs(e[:, :2]).max(1) < e[:, 2] * 1.02)); g = (e[k, :2] / e[k, 2:] * f + 320).astype(int).clip(1, 638); w = np.stack([d[g[:, 1] + b, g[:, 0] + a] for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]); near[k] |= (w.min(0) - .01 < e[k, 2]) & (e[k, 2] < w.max(0) + .01)
            return near.mean()
        here = fits(); away = {(kind, axis, sign): fits(**{kind: np.eye(3)[axis] * sign * size}) for kind, size in (("turned", .5), ("moved", .1)) for axis in range(3) for sign in (-1, 1)}; assert here > .7 and here > max(away.values()), (c["label"], here, max(away, key=away.get), max(away.values()))     # what does not fit is hidden from the middle of the car
    env.close()

@pytest.mark.parametrize("name", WANT)
def test_it_sees(name):
    env = streetloom.make(rig=name, rig_scale=.25, device="cpu", auto_reset=False); env.reset(seed=4); [env.step(images=False) for _ in range(20)]; o = env.step()[0]; cams, lidars, radars, *_ = WANT[name]
    pick = lambda key, i: np.array(o[key][i][0] if isinstance(o[key], list) else o[key][0, i]); assert [c["label"] for c in env.camera_list] == [c["label"] for c in streetloom.rig(name)["cameras"]]
    for i, c in enumerate(env.camera_list):
        d, s, t = pick("depth", i), pick("semantic", i), pick("instance", i); assert d.shape == (c["height"], c["width"]) and ((s > 0).mean() > .999 if c["width"] != c["height"] else .65 < (s > 0).mean() < .69), c["label"]    # the lens fills the picture, corners too, but a fisheye makes a circle
        assert pick("rgb", i).std() > 10 and (s == 1).any()
    assert len(o.get("lidar", [])) == lidars and len(o.get("radar", [])) == radars
    ground = 0
    for k, p, t in zip(env.lidars, o["lidar"], o["lidar_tag"]):
        p, t = np.array(p[0]), np.array(t[0]); hit = p[:, 3] > 0; assert hit.mean() > (.05 if k["label"] == "sick" else .4), k["label"]; R = streetloom.cameras.axes({**k}); up = p[:, 0] * R[2][2] - p[:, 1] * R[0][2] - p[:, 2] * R[1][2] + k["z"]; near = hit & (t[:, 0] == 1) & (np.linalg.norm(p[:, :3], axis=1) < 12)
        if near.sum() > 50: ground += 1; assert abs(np.median(up[near])) < .12, (k["label"], np.median(up[near]))      # the road is at the height of the road, turned upside down or not
    assert ground
    for k, p in zip(env.radars, o.get("radar", [])): p = np.array(p[0]); hit = p[:, 3] > 0; assert hit.any() and np.degrees(np.abs(p[hit, 1])).max() <= k["fov"] / 2 + 1.5; a = np.degrees(np.abs(p[hit, 1])); assert not k["cone"] or (p[hit, 3] <= np.interp(np.maximum(a - 1.5, 0), *zip(*k["cone"])) + .5).all()
    env.close()
def test_radar_sees_less_far_to_the_sides():
    env = streetloom.make(cameras=None, device="cpu", radar=dict(points=20000, fov=120, tall=10, range=250, pitch=0, z=1.5, cone=[(9, 200), (10, 60), (60, 15)])); far = np.zeros(2)
    for i in range(6):
        p = np.array(env.reset(seed=i)["radar"][0]).reshape(-1, 4); p = p[p[:, 3] > 0]; a = np.degrees(np.abs(p[:, 1])); assert (p[:, 3] <= np.interp(a, [9, 10, 60], [200, 60, 15]) + .02).all(); far = np.maximum(far, [p[a < 9, 3].max(), p[a > 40, 3].max()])
    assert far[0] > 80 and 33.1 > far[1] > 20; env.close()
    with pytest.raises(ValueError, match="cone"): streetloom.make(cameras=None, device="cpu", radar=dict(cone=[(9, 200), (5, 60)]))
def test_parts_can_be_changed_and_replayed(tmp_path):
    env = streetloom.make(rig="nuscenes", rig_scale=.1, lidar=None, device="cpu", vehicles=5, pedestrians=5); assert not env.lidars and len(env.radars) == 5 and len(env.camera_list) == 6; f = str(tmp_path / "a.lsr"); env.record(f); [env.step(images=False) for _ in range(5)]; env.stop_recording(); env.close()
    seen = [len(o["rgb"]) for o in streetloom.Replay(f, **streetloom.rig("waymo", .1))]; assert seen == [5] * 6
def test_nuscenes_files_have_the_frames_of_nuscenes(tmp_path):
    """Calibration of the written files next to that of a real car of nuScenes: the axes of the LiDAR, and the rear axle as origin. A network that learned from the real recordings needs both."""
    import json
    with streetloom.make(rig="nuscenes", rig_scale=.1, device="cpu", vehicles=5, pedestrians=5, outputs=("rgb", "boxes")) as env, streetloom.Dataset(str(tmp_path), env, ("nuscenes",), every=2, val=0) as d: env.reset(seed=1); [d.step() for _ in range(2)]
    T = {n: json.load(open(next(tmp_path.rglob(n + ".json")), encoding="utf8")) for n in ("sensor", "calibrated_sensor")}; c = {s["channel"]: next(c for c in T["calibrated_sensor"] if c["sensor_token"] == s["token"]) for s in T["sensor"]}
    for n, t, q in (("LIDAR_TOP", (.943713, 0., 1.84023), (.7077955, -.0064922, .0106462, -.7063073)), ("CAM_FRONT", (1.70079, .0159456, 1.510958), (.4998015, -.5030317, .4997799, -.4973885))):
        assert np.allclose(c[n]["translation"], t, atol=.002) and abs(np.dot(c[n]["rotation"], q)) > .99999, n
def test_nuscenes_boxes_leave_the_mirrors_out():
    """The width of every vehicle in the files is that of its body, which the simulation knows by itself."""
    with streetloom.make(map="region", cameras="surround", width=640, height=360, vehicles=100, pedestrians=10, device="cpu", outputs=("rgb", "boxes")) as env:
        env.reset(seed=2); b = env.step()[0]["boxes"][0].reshape(-1, 20); a = env.world().actors; n = 0
        for r in b[(b[:, 6] > 20) & (b[:, 0] >= env.first_actor)]:
            k = int(r[0]) - env.first_actor; body = a[k] if k < len(a) else None
            if body is None or body[0] != 1: continue
            n += 1; m = env._mirrors(r[14:17]); assert abs(r[15] - m - body[11]) < .06, (r[14:17], m, body[10:13])
        assert n > 5

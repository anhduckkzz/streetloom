"""The sensors of known datasets against what is published about them. The last tests need a GPU with ray tracing."""
import numpy as np, pytest
import streetloom

# cameras, LiDARs, radars, directions of the cameras (left positive), full horizontal view in degrees without distortion, lowest and highest camera
WANT = {
    "nuplan": (8, 5, 0, [0, 55, -55, 112, -112, 141, -141, 180], [64] * 8, (1.79, 1.98)),
    "argoverse2": (9, 2, 0, [0, 45, -45, 99, -99, 153, -153, 0, 0], [47] + [63] * 8, (1.44, 1.77)),
    "waymo": (5, 5, 0, [0, 45, -45, 90, -90], [50] * 5, (2.11, 2.12)),
    "ncore": (7, 1, 5, [0, 0, 67, -67, 152, -157, 180], [120, 30, 120, 120, 70, 70, 30], (.46, 1.65)),
    "nuscenes": (6, 1, 5, [0, 56, -56, 110, -110, 180], [65] * 5 + [90], (1.49, 1.60)),
    "kitti360": (4, 2, 0, [0, 0, 90, -90], [104, 104, 193, 192], (1.54, 1.98)),
    "pandaset": (6, 2, 0, [0, 58, -58, 90, -90, 180], [52] + [92] * 5, (1.97, 2.25)),
    "pccr_r1": (8, 1, 0, [0, 43, -41, 90, -90, 135, -135, 180], [65] * 8, (.64, 1.4)),
    "pccr_r9": (7, 1, 0, [0, 0, 65, -67.5, 140.5, -142.5, 180], [120] + [75] * 6, (1.2, 3.34))}
def off(a, b): return abs((a - b + 180) % 360 - 180)
def settled(name, scale=1.): return [streetloom.cameras.settle(c, 1, 1) for c in streetloom.rig(name, scale)["cameras"]]

def test_all_are_there(): assert set(streetloom.RIGS) == set(WANT)
@pytest.mark.parametrize("name", WANT)
def test_layout_is_the_published_one(name):
    r = streetloom.rig(name); cams, lidars, radars, yaw, view, (low, high) = WANT[name]; c = settled(name); assert (len(c), len(r["lidar"]), len(r["radar"] or [])) == (cams, lidars, radars)
    for k, y, v in zip(c, yaw, view):
        wide = sum(np.degrees(abs(x - k["center"][0]) / k["focal"][0] if k["lens"] == "kannala_brandt" else np.arctan(abs(x - k["center"][0]) / k["focal"][0])) for x in (0, k["width"]))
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

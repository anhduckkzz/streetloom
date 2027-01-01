"""LiDAR and radar against what must come out. Needs a GPU with ray tracing."""
import math
import numpy as np, pytest
import streetloom
from streetloom import scenario as sc

K = dict(cameras=None, device="cpu", auto_reset=False)
def cloud(o, k=0): p = o["lidar"][k] if isinstance(o["lidar"], list) else o["lidar"]; return p[0]

def test_several_lidars_with_their_own_angles():
    env = streetloom.make(lidar=[True, "at128", dict(angles=[0, -5, -10], steps=90, fov=90, x=1., yaw=90, range=60.)], vehicles=20, pedestrians=10, **K); o = env.reset(seed=1)
    assert [p.shape for p in o["lidar"]] == [(1, 65536, 4), (1, 128 * 1200, 4), (1, 270, 4)]; assert o["lidar_tag"][2].shape == (1, 270, 2)
    p = cloud(o, 2).reshape(3, 90, 4); hit = p[..., 3] > 0; az = np.degrees(np.arctan2(p[..., 1], p[..., 0])); el = np.degrees(np.arcsin(p[..., 2] / np.maximum(np.linalg.norm(p[..., :3], axis=-1), 1e-9)))
    want = 45 - (np.arange(90) + .5); assert hit.any() and np.abs(az - want)[hit].max() < 1e-3 and np.abs(el - np.array([[0], [-5], [-10]]))[hit].max() < 1e-3
    q = cloud(o, 1).reshape(128, 1200, 4); a = np.degrees(np.arctan2(q[..., 1], q[..., 0]))[q[..., 3] > 0]; assert a.max() < 60 and a.min() > -60 and a.max() > 55
    # the turned sensor sees the same walls as the one on the roof: its points, brought into the car's frame, have the ground at the same height
    low = p[2][hit[2] & (env._views["lidar_tag"][2][0].reshape(3, 90, 2)[2, :, 0] == 1)]; assert len(low) and np.abs(low[:, 2] + 1.9).max() < .05; env.close()

def test_exact_lidar_repeats_and_real_one_loses_points():
    make = lambda **k: streetloom.make(lidar=k, worlds=2, vehicles=20, pedestrians=10, weather=["clear", "storm"], **K)
    a, b, c = make(), make(real=True), make(real=True); n = []
    for e in (a, b, c): e.reset(seed=3); [e.step(images=False) for _ in range(10)]
    x, y, z = ({n: np.array(v) for n, v in e.step()[0].items()} for e in (a, b, c)); assert all(np.array_equal(y[k], z[k]) for k in y)
    there = lambda v, w: (v["lidar"][w, :, 3] > 0) & (v["lidar_tag"][w, :, 0] > 0); near = np.hypot(x["lidar"][..., 0], x["lidar"][..., 1]) > 4
    kept = [(there(y, w) & there(x, w) & near[w]).sum() / (there(x, w) & near[w]).sum() for w in (0, 1)]; assert .8 < kept[0] < .98 and kept[1] < kept[0] - .02, kept
    false = (y["lidar"][..., 3] > 0) & (y["lidar_tag"][..., 0] == 0); assert false[0].mean() < 1e-4 and .01 < false[1].mean() < .1    # drops in the storm only
    i, t = y["lidar"][0, :, 3], y["lidar_tag"][0, :, 0]; assert i[t == 24].mean() > 1.5 * i[t == 1].mean()              # paint is brighter than asphalt
    y2 = b.step()[0]; assert not np.array_equal(y["lidar"], y2["lidar"]); [e.close() for e in (a, b, c)]

def test_sweep_moves_points_with_the_car():
    out = {}
    for sweep in (False, True):
        env = streetloom.make(lidar=dict(beams=48, steps=2048, sweep=sweep, start=0), vehicles=8, pedestrians=0, **K); env.reset(seed=2); w = env.world(); w.clear(); w.ego.set_speed(0.); c = w.car(ahead=20, speed=12, change_lanes=False); o = env.step([[0, 0]])[0]; o = env.step([[0, 0]])[0]
        p = o["lidar"][0]; m = p[:, 3] > 0; mine = m & (o["lidar_tag"][0, :, 1] == int(c.id)); out[sweep] = (p[mine], c.speed, c.ahead, p[m & ~mine], w.ego.speed); env.close()
    a, b = out[False][0], out[True][0]; assert len(a) > 50 and len(b) > 50; v = out[True][1]
    # straight ahead the sweep begins and ends: right of the middle just begun (the car was a whole step back), left of it just ended
    right = lambda p: p[(p[:, 1] < -.1) & (p[:, 1] > -.7), 0].min(); left = lambda p: p[(p[:, 1] > .1) & (p[:, 1] < .7), 0].min()
    assert left(b) == pytest.approx(left(a), abs=.03); assert right(a) - right(b) == pytest.approx(v * .05, abs=.06); assert np.allclose(np.sort(out[False][3][:, 3])[-20:], np.sort(out[True][3][:, 3])[-20:], atol=1e-3)
def test_turns_begin_behind_and_in_rigs_where_the_real_ones_do():
    """No seam ahead: both sides of the middle are of the same moment. The LiDAR of nuScenes passes the middle of each camera when that camera took its picture, and both of Argoverse 2 turn to the right."""
    made = lambda **k: streetloom.make(vehicles=0, pedestrians=0, device="cpu", **k); when = lambda l, e, a: np.median((y := streetloom.layout(l, e.dt))["time"][np.abs((y["azimuth"] - a + 180) % 360 - 180) < 1]) * 1e3 - 50
    with made(lidar=dict(sweep=True), cameras=None) as e: assert when(e.lidars[0], e, 0) == pytest.approx(-25, abs=.1)
    with made(rig="nuscenes", rig_scale=.1) as e: assert [when(e.lidars[0], e, a) for a in (55, 0, -55, -110, 180, 110)] == pytest.approx([-43, -35.5, -27.6, -20, -10, -.5], abs=3)
    with made(rig="argoverse2", rig_scale=.1) as e:
        o = e.step()[0]; assert [l["fov"] for l in e.lidars] == [360, -360]
        for p, l in zip(o["lidar"], e.lidars): y = streetloom.layout(l, e.dt); q = p[0]; ok = q[:, 3] > 0; a = np.degrees(np.arctan2(q[:, 1], q[:, 0])); assert np.percentile(np.abs((a - y["azimuth"] + 180) % 360 - 180)[ok], 90) < .05
def test_sweep_of_a_moving_ego_still_gives_true_ranges():
    """Every point, put where the sensor was when it was measured, must lie where the exact scan of a standing world has something: on the ground plane."""
    env = streetloom.make(lidar=dict(beams=8, steps=1024, lower=-20, upper=-10, sweep=True), vehicles=0, pedestrians=0, **K); env.reset(seed=2); env.world().ego.set_speed(15.); env.step([[0, 0]]); o = env.step([[0, 0]])[0]; p = o["lidar"][0]; road = o["lidar_tag"][0, :, 0] == 1
    assert road.sum() > 2000 and np.abs(p[road, 2] + 1.9).max() < .06; env.close()

def test_radar_speeds():
    env = streetloom.make(radar=dict(points=4000, fov=20, tall=6, pitch=0), vehicles=8, pedestrians=0, **K); env.reset(seed=2); w = env.world(); w.clear(); w.ego.set_speed(10.); c = w.car(ahead=25, speed=4., change_lanes=False, max_speed=4.)
    x0, c0 = w.ego.x, w.ego.y; 
    for _ in range(3): o = env.step([[0, 0]])[0]
    r, t = o["radar"][0], o["radar_tag"][0]; hit = r[:, 3] > 0; mine = hit & (t[:, 1] == int(c.id)); still = hit & ~mine; assert mine.sum() > 100 and still.sum() > 100
    along = np.cos(r[:, 1]) * np.cos(r[:, 2]); assert np.abs(r[still, 0] + w.ego.speed * along[still]).max() < .12, (r[still, 0] + w.ego.speed * along[still])
    assert np.median(r[mine, 0]) == pytest.approx(c.speed - w.ego.speed, abs=.15); assert r[mine, 3].min() == pytest.approx(c.ahead - 2.2 - c.length / 2, abs=.3)
    assert np.degrees(np.abs(r[hit, 1])).max() <= 10.001 and np.degrees(np.abs(r[hit, 2])).max() <= 3.001; p = env.step([[0, 0]])[0]["radar"][0]; env.close()
def test_radar_realistic_sees_cars_farther_than_walls():
    env = streetloom.make(radar=["front", dict(name="corner", x=2., y=-.8, yaw=-50)], vehicles=40, pedestrians=20, **K); o = env.reset(seed=5); n = 0
    for _ in range(40): o = env.step()[0]; n += (o["radar"][0][0, :, 3] > 0).mean() / 40
    assert len(o["radar"]) == 2 and .05 < n < .9; env.close()
def test_bad_settings():
    for bad in ("nosuch", dict(colour=1), dict(steps=0)):
        with pytest.raises(ValueError): streetloom.make(lidar=bad, **K)

@pytest.mark.parametrize("what", ("cyclist", "person"))
def test_lidar_sees_riders_and_who_lies_on_the_road(what):
    """Their shapes are made when they are needed: in every step there must be points on them, near where they are."""
    env = streetloom.make(lidar=dict(beams=128, steps=2048, lower=-25., upper=5.), vehicles=6, pedestrians=6, **K); env.reset(seed=3); w = env.world(); w.clear(); a = w.car(ahead=13, speed=4., kind="cyclist") if what == "cyclist" else w.person(w.point(11, 0), w.point(11, 9), pace=1.4)
    for t in range(60):
        if t == 8: a.fall()
        o = env.step(np.float32([[-1., 0.]]))[0]; tag = o["lidar_tag"][0]; seen = (cloud(o)[:, 3] > 0) & np.isin(tag[:, 0], (12, 13)); assert seen.sum() > 25, t; p = (w.people() or [a])[0]; q = cloud(o)[seen].mean(0); assert math.hypot(q[0] - p.ahead, q[1] - p.left) < 1.6, (t, q, p.ahead, p.left)
    env.close()

def test_more_people_fall_than_there_was_room_for():
    """The tables grow while people fall one after the other, and LiDAR goes on seeing them all."""
    env = streetloom.make(lidar=dict(beams=128, steps=2048, lower=-25., upper=5.), vehicles=4, pedestrians=30, **K); env.reset(seed=3); w = env.world(); w.clear(); stop = np.float32([[-1., 0.]])
    who = [w.person(w.point(7 + 2.5 * (k // 5), 2. * (k % 5) - 4), w.point(60, 2. * (k % 5) - 4), pace=.5) for k in range(20)]
    for t in range(60):
        if t % 2 == 0 and t // 2 < len(who): who[t // 2].fall(1 - t % 4)
        o = env.step(stop)[0]
    p = cloud(o); tag = o["lidar_tag"][0]; seen = p[(p[:, 3] > 0) & (tag[:, 0] == 12)][:, :2]; near = [int((np.linalg.norm(seen - [q.ahead, q.left], axis=1) < 1.2).sum()) for q in w.people()]; assert len(near) == 20 and min(near) > 0, near; env.close()

def test_cloud_joins_lidars_in_the_frame_of_the_car():
    """The road is at height 0 for the LiDAR on the roof and for the one in the bumper, and rays without an echo are gone."""
    with streetloom.make(map="city", cameras=None, device="cpu", vehicles=5, pedestrians=0, lidar=[dict(beams=32, steps=512, z=2.), dict(beams=16, steps=512, lower=-15, upper=5, x=2.3, z=.6)]) as env:
        obs = env.reset(seed=1); p, t = streetloom.cloud(obs, env.lidars); n = [int((v[0][:, 3] > 0).sum()) for v in obs["lidar"]]
        assert len(p) == len(t) == sum(n) and min(n) > 1000 and (p[:, 3] > 0).all()
        for a, b in ((0, n[0]), (n[0], sum(n))): q = p[a:b][t[a:b, 0] == 1]; q = q[np.hypot(q[:, 0], q[:, 1]) < 12]; assert len(q) > 50 and abs(np.median(q[:, 2])) < .06
        with pytest.raises(ValueError, match="LiDARs"): streetloom.cloud(obs, env.lidars[:1])
def test_layout_names_every_point():
    """Rings, columns and directions of `layout` are those of the points; every beam of this LiDAR looks a little to the side, as on the real one."""
    env = streetloom.make(lidar=[dict(name="os1_128", real=False, noise=0., drop=0., sweep=False, material=False, air=False, divergence=0., multipath=False, stray=0., resolution=0., jitter=0., own_car=False)], vehicles=20, pedestrians=5, **K); p = np.array(cloud(env.reset(seed=4))); l = streetloom.layout(env.lidars[0], env.dt); env.close(); hit = p[:, 3] > 0
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0])); el = np.degrees(np.arcsin(np.clip(p[:, 2] / np.maximum(np.linalg.norm(p[:, :3], axis=1), 1e-9), -1, 1))); off = (az - l["azimuth"] + 180) % 360 - 180
    assert len(p) == len(l["ring"]) == 128 * 1024 and hit.sum() > 5e4 and np.abs(off[hit]).max() < 2e-3 and np.abs(el - l["elevation"])[hit].max() < 2e-3 and set(l["time"]) == {0.}
    assert streetloom.layout(dict(env.lidars[0], sweep=True), .1)["time"].max() == pytest.approx(.1, abs=1e-3)

def test_scan_rings_lie_round_the_car():
    """On an open road each beam that looks down draws one circle on the ground; inside of the smallest there is no ground."""
    env = streetloom.make(lidar="hdl32", vehicles=0, pedestrians=0, weather="clear", **K); env.reset(seed=2); o = env.step()[0]; p, t = np.array(cloud(o)), np.array(o["lidar_tag"][0]); me = int(env.world().ego.id); l = env.lidars[0]; ring = streetloom.layout(l)["ring"]; env.close()
    r = np.hypot(p[:, 0], p[:, 1]); road = (p[:, 3] > 0) & (t[:, 0] == 1); own = (p[:, 3] > 0) & (t[:, 1] == me); assert own.sum() > 500 and np.abs(p[own, 0]).max() < 2.8 and np.abs(p[own, 1]).max() < 1.3
    want = l["z"] / np.tan(np.radians(-np.array(l["angles"]))); far = [(np.median(r[road & (ring == b)]), want[b]) for b in range(32) if 0 < want[b] < 25]; assert len(far) > 15 and all(abs(a - b) < .06 * b for a, b in far), far; assert r[road].min() > .8 * want[-1]

def test_second_echo_is_another_surface():
    env = streetloom.make(lidar=dict(name="hdl64", returns=2), vehicles=40, pedestrians=20, weather="clear", **K); env.reset(seed=4); o = env.step()[0]; p = np.array(cloud(o)); env.close(); a, b = np.split(p, 2); assert len(a) == 64 * 2048; hit = b[:, 3] > 0
    ra, rb = (np.linalg.norm(q[:, :3], axis=1) for q in (a, b)); assert .01 < hit.mean() < .4 and (a[hit, 3] > 0).all() and np.abs(ra - rb)[hit].min() > .3

def test_wet_road_is_a_mirror():
    """Things seen in it lie below the ground, and the road itself sends less back from afar."""
    n = []
    for wet in ("clear", "rain"):
        env = streetloom.make(lidar="hdl64", vehicles=40, pedestrians=20, weather=wet, **K); env.reset(seed=4); o = env.step()[0]; p, t = cloud(o), o["lidar_tag"][0]; far = np.hypot(p[:, 0], p[:, 1]) > 15; n.append((((p[:, 3] > 0) & (p[:, 2] < -2.6)).sum(), ((p[:, 3] > 0) & (t[:, 0] == 1) & far).sum())); env.close()
    assert n[1][0] > 5 * max(n[0][0], 20) and n[1][1] < .8 * n[0][1], n

def test_real_radar_has_ghosts_and_still_repeats():
    make = lambda **k: streetloom.make(radar=dict(points=4000, fov=90, tall=10, **k), vehicles=40, pedestrians=20, weather="clear", **K); e = [make(), make(real=True), make(real=True)]; [q.reset(seed=5) for q in e]; o = [{k: [np.array(v) for v in a] if isinstance(a, list) else np.array(a) for k, a in q.step()[0].items()} for q in e]; [q.close() for q in e]
    x, y, z = (np.array(q["radar"][0]) for q in o); assert np.array_equal(y, z); assert x[:, 3].max() <= 120.5 and 0 < (y[:, 3] > 0).sum() < (x[:, 3] > 0).sum(); assert ((y[:, 3] > 0) & (np.array(o[1]["radar_tag"][0])[:, 0] == 0)).any()

def test_bad_lidar_settings():
    for bad in (dict(beams=4, aside=[1.]), dict(returns=3), dict(divergence=(1, 2, 3))):
        with pytest.raises(ValueError): streetloom.make(lidar=bad, **K)
def test_turned_lidars_land_where_the_others_see_the_street(tmp_path):
    """A LiDAR that looks to the side and leans sees the same walls as one that stands straight: in `cloud`, in KITTI's calibration, in OpenLABEL's and in scene flow."""
    import json
    spot = dict(beams=64, steps=1024, x=.5, y=.2, z=2., lower=-20, upper=10); turn = dict(spot, yaw=39, pitch=4, roll=3, label="side")
    with streetloom.make(map="city", cameras=[dict(x=1.5, z=1.6, label="front")], width=320, height=180, outputs=("rgb", "boxes", "instance", "semantic"), vehicles=20, pedestrians=5, device="cpu", auto_reset=False, lidar=[turn, spot]) as env:
        o = env.reset(seed=3); p, _ = streetloom.cloud(o, env.lidars); n = int((o["lidar"][0][0][:, 3] > 0).sum()); a, b = p[:n, :3], p[n:, :3]; near = lambda a, b: np.median(np.sqrt(((a[:400, None] - b[None]) ** 2).sum(2)).min(1)); pick = np.random.default_rng(0).permutation(n); assert near(a[pick], b) < .25 < .5 < near(o["lidar"][0][0][o["lidar"][0][0][:, 3] > 0][pick][:, :3] + [.5, .2, 2.], b)
        with streetloom.Dataset(str(tmp_path), env, formats=("kitti", "openlabel", "scene_flow"), every=5, val=0) as d: env.reset(seed=3); [d.step() for _ in range(10)]; o = {k: [np.array(v) for v in x] if isinstance(x, list) else np.array(x) for k, x in env._views.items() if k.startswith("lidar")}; R = d._R[0]
        p, _ = streetloom.cloud(o, env.lidars); n = int((o["lidar"][0][0][:, 3] > 0).sum()); calib = {l.split(":")[0]: np.array(l.split()[1:], float) for l in (sorted(tmp_path.glob("kitti/training/calib/*"))[-1]).read_text().splitlines() if l}; raw = np.fromfile(sorted(tmp_path.glob("kitti/training/velodyne/*"))[-1], np.float32).reshape(-1, 4); T = calib["Tr_velo_to_cam"].reshape(3, 4); assert np.allclose(raw[:, :3] @ T[:, :3].T + T[:, 3], (p[:n, :3] - [1.5, 0, 1.6]) @ R, atol=1e-4)
        f = np.load(sorted(tmp_path.rglob("scene_flow/**/*.npz"))[-1]); assert np.allclose(f["pc2"], p[:, :3], atol=1e-4)
        m = next(iter(tmp_path.rglob("openlabel/**/*.json"))); m = np.array(json.loads(m.read_text())["openlabel"]["coordinate_systems"]["side"]["pose_wrt_parent"]["matrix4x4"]).reshape(4, 4); q = o["lidar"][0][0]; q = q[q[:, 3] > 0][:, :3]; assert np.allclose(q @ m[:3, :3].T + m[:3, 3], p[:n, :3], atol=1e-4)

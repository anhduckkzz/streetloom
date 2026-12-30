"""Lenses, film, motion, events and boxes of the cameras against what must come out. Needs a GPU with mesh shaders."""
import numpy as np, pytest
import streetloom

K = dict(device="cpu", auto_reset=False, width=640, height=360)
def run(cams, steps=20, seed=4, **k):
    env = streetloom.make(cameras=cams, **{**K, **k}); env.reset(seed=seed); [env.step(images=False) for _ in range(steps)]; return env
def copy(o): return {n: [np.array(a) for a in v] if isinstance(v, list) else np.array(v) for n, v in o.items()}
def last(cams, **k):
    """A copy of what the cameras see: the images themselves die with their environment."""
    env = run(cams, **k); o = copy(env.step()[0]); env.close(); return o
def alike(a, b):
    """Share of pixels that are exactly the same. Where a view lies in the shared image changes the rounding of a few slivers of triangles, always in the same way."""
    d = np.asarray(a) != np.asarray(b); return 1 - (d.any(-1) if d.ndim > 2 else d).mean()
def grid(c): return np.meshgrid(np.arange(c["width"]) + .5, np.arange(c["height"]) + .5)
def rays(c, z):
    """Points of the car's frame seen by an ordinary camera with depth `z`."""
    x, y = grid(c); p = np.stack([(x - c["center"][0]) / c["focal"][0] * z, (y - c["center"][1]) / c["focal"][1] * z, z], -1); return p @ streetloom.cameras.axes(c) + [c["x"], c["y"], c["z"]]

FISH = dict(x=1.2, lens="equidistant", fov=190, width=600, height=600)
def test_each_camera_keeps_its_picture_in_any_company():
    a = dict(x=1.2); b = dict(x=-1.2, yaw=180, fov=110, width=400, height=300); alone = [last([c], worlds=2) for c in (a, b, FISH)]; env = run([a, b, FISH], worlds=2); o = env.step()[0]
    assert [x.shape for x in o["rgb"]] == [(2, 360, 640, 3), (2, 300, 400, 3), (2, 600, 600, 3)]
    for n in ("rgb", "depth", "semantic", "instance"):
        for i in range(3):
            for w in range(2): assert alike(o[n][i][w], alone[i][n][w, 0]) > .998, (n, i, w)
def test_a_lens_without_distortion_is_a_pinhole():
    env = run([dict(x=1.2), dict(x=1.2, lens="radial")], outputs=streetloom.IMAGES); o = env.step()[0]; s, d, c = o["semantic"][0], o["depth"][0], o["rgb"][0].astype(int); near = (d[0] > 0) & (d[0] < 60) & (s[0] != 9)
    assert (s[0] == s[1])[near].mean() > .985 and np.median(np.abs(c[0] - c[1])[near]) <= 2; x, y = grid(env.camera_list[0]); f = env.camera_list[0]["focal"][0]; far = d[0] * np.sqrt(1 + ((x - 320) / f) ** 2 + ((y - 180) / f) ** 2); same = near & (o["instance"][0, 0] == o["instance"][0, 1]); assert np.median(np.abs(far - d[1])[same] / far[same]) < 1e-3
    assert np.median(np.abs(o["flow"][0, 0] - o["flow"][0, 1])[same]) < .05 and (np.abs(o["normal"][0, 0].astype(int) - o["normal"][0, 1]).max(-1) <= 2)[same & (s[0] != 10)].mean() > .97    # not grass: its blades are thinner than a pixel
@pytest.mark.parametrize("lens", [dict(FISH), dict(FISH, lens="kannala_brandt", k=(-.02, .003, -.001), yaw=20, pitch=-10, roll=5), dict(FISH, lens="ftheta", fov=150, k=(0, .0045, 0, 1e-9)), dict(FISH, lens="equisolid", fov=170), dict(FISH, lens="stereographic", fov=200), dict(FISH, lens="radial", fov=95, k=(-.1, .01), center=(310, 290))])
def test_wide_lenses_put_points_where_their_formula_says(lens):
    env = run([dict(x=1.2, fov=80), lens], outputs=("depth", "instance", "semantic")); o = env.step()[0]; a, b = env.camera_list; z = o["depth"][0][0]; p = rays(a, z); xy, ok = streetloom.project(b, p); ids = o["instance"][0][0]; still = (ids > 0) & (z < 80) & (o["semantic"][0][0] != 9)
    ok &= still; q = xy[ok].astype(int); far = np.linalg.norm(p[ok] - [b["x"], b["y"], b["z"]], axis=1); assert ok.sum() > 20000; same = o["instance"][1][0][q[:, 1], q[:, 0]] == ids[ok]; assert same.mean() > .9
    assert np.median(np.abs(o["depth"][1][0][q[:, 1], q[:, 0]] - far)[same] / far[same]) < .01
    x, y = grid(b); lit = o["depth"][1][0] > 0; assert lit.any()
def test_flow_leads_to_the_picture_before():
    env = run([dict(x=1.2), dict(FISH, width=360, height=360)], outputs=("instance", "flow", "depth", "semantic")); a = copy(env.step()[0]); b = env.step()[0]
    for i, c in enumerate(env.camera_list):
        x, y = grid(c); f = b["flow"][i][0]; px, py = np.floor(x - f[..., 0]).astype(int), np.floor(y - f[..., 1]).astype(int); ids = b["instance"][i][0]; ok = (px >= 0) & (py >= 0) & (px < c["width"]) & (py < c["height"]) & (ids > 0) & (b["semantic"][i][0] != 9)
        hit = a["instance"][i][0][py[ok], px[ok]] == ids[ok]; assert ok.mean() > .3 and hit.mean() > .95, hit.mean(); assert np.abs(f[ok]).max() > 5
def test_nothing_moves_nothing_flows():
    env = run([dict(x=1.2)], steps=3, outputs=("flow", "events", "normal"), vehicles=0, pedestrians=0); env.world().ego.set_speed(0.); [env.step([[-1, 0]], images=False) for _ in range(60)]; env.step([[-1, 0]]); o = env.step([[-1, 0]])[0]   # its springs come to rest first
    assert np.abs(o["flow"]).max() < .01 and (o["events"] != 0).mean() < 1e-3
def test_normals_agree_with_depth():
    env = run([dict(x=1.2)], outputs=("normal", "depth", "instance", "semantic")); o = env.step()[0]; n = o["normal"][0, 0] / 127.; z = o["depth"][0, 0]; c = env.camera_list[0]; p = (rays(c, z) - [c["x"], c["y"], c["z"]]) @ streetloom.cameras.axes(c).T; d = np.cross(p[1:, :-1] - p[:-1, :-1], p[:-1, 1:] - p[:-1, :-1]); d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
    ids = o["instance"][0, 0]; one = (ids[1:, :-1] == ids[:-1, :-1]) & (ids[:-1, 1:] == ids[:-1, :-1]) & (ids[:-1, :-1] > 0) & np.isin(o["semantic"][0, 0, :-1, :-1], (1, 2, 3)) & (z[:-1, :-1] < 30); assert one.sum() > 20000 and ((d * n[:-1, :-1]).sum(-1)[one] > .98).mean() > .95
    assert np.abs(np.linalg.norm(n[ids > 0], axis=-1) - 1).max() < .02 and not n[ids == 0].any(); assert ((n * p).sum(-1) / np.maximum(np.linalg.norm(p, axis=-1), 1e-9))[ids > 0].max() < .01
def test_boxes_are_those_of_the_instance_image():
    env = run([dict(x=1.2), dict(FISH)], worlds=2, outputs=("instance", "boxes", "semantic", "depth"), max_boxes=400, vehicles=40, pedestrians=80); o = env.step()[0]; seen = 0
    for w in range(2):
        for i in range(2):
            ids, sem, b = o["instance"][i][w], o["semantic"][i][w], o["boxes"][w, i]; b = b[b[:, 0] > 0]; assert len(b) < 400 and (np.diff(b[:, 19]) >= 0).all(); want = np.isin(sem, (7, 8, *range(12, 20)))
            assert set(np.unique(ids[want])) == set(b[:, 0].astype(int)); assert b[:, 6].sum() == want.sum()
            for r in b[:60]:
                y, x = np.nonzero((ids == int(r[0])) & want); assert (r[2:7] == [x.min(), y.min(), x.max() + 1, y.max() + 1, len(x)]).all(); assert r[7] <= r[2] and r[8] <= r[3] and r[9] >= r[4] and r[10] >= r[5]; seen += 1
                xy, ok = streetloom.project(env.camera_list[i], r[11:14]); assert not ok or (r[7] - 3 <= xy[0] <= r[9] + 3 and r[8] - 3 <= xy[1] <= r[10] + 3)
    assert seen > 60; a = env.world(); cars = {int(c.id): c for c in a.cars()}; near = [r for r in o["boxes"][0, 0] if int(r[0]) in cars]; assert near
    for r in near[:5]: c = cars[int(r[0])]; assert r[18] == pytest.approx(c.speed, abs=1e-3) and abs(r[14] - c.length) < .3
def test_exposure_noise_and_tone():
    plain = dict(x=1.2); env = run([plain, dict(plain, ev=1.), dict(plain, exposure="auto"), dict(plain, noise=.0001), dict(plain, noise=(.015, .003)), dict(plain, tone="standard"), dict(plain, vignette=.5), dict(plain, tone="clipped", glare=0), dict(plain, tone="clipped", glare=0, white=(1.5, 1, 1))], weather="night"); o = env.step()[0]["rgb"][0].astype(float); m = o.mean((1, 2, 3))
    assert m[1] > m[0] * 1.1 and m[2] != m[0]; assert (np.abs(o[3] - o[0]).max(-1) <= 2).mean() > .998; d = o[4] - o[0]; free = (o[0] > 40) & (o[0] < 215); assert abs(d[free].mean()) < .8 and 1 < d[free].std() < 15;  # hardly a shift: only the bend of the tone curve leaves one, a quarter of it at half the noise
    assert np.abs(o[5] - o[0]).mean() > 1
    assert (o[6][170:190, 310:330] - o[0][170:190, 310:330]).mean() == pytest.approx(0, abs=1) and o[6][:20, :20].mean() < o[0][:20, :20].mean(); assert o[8][..., 0].mean() > o[7][..., 0].mean() and alike(o[8][..., 1], o[7][..., 1]) > .998  # film mixes the colours, this curve does not
    day = last([dict(plain, exposure="auto")], weather="clear")["rgb"]; assert 70 < day.mean() < 160; again = last([dict(plain, noise=True)])["rgb"]; assert np.array_equal(again, last([dict(plain, noise=True)])["rgb"])
def test_events_follow_the_light():
    cam = dict(x=1.2, tone="raw", event_threshold=.2); env = run([cam], steps=5, outputs=("rgb", "events")); o = env.reset(seed=4); assert not o["events"].any(); a = o["rgb"][0, 0].astype(float).copy(); o = env.step()[0]; b = o["rgb"][0, 0].astype(float); n = o["events"][0, 0].copy(); t = o["event_times"][0, 0]
    lum = lambda c: np.log(np.maximum(((c / 255) @ [.2126, .7152, .0722]), .004) + .001); good = (a.min(-1) > 25) & (b.min(-1) > 25) & (a.max(-1) < 250) & (b.max(-1) < 250); change = lum(b) - lum(a); assert (np.abs(change - n * .2)[good] < .24).mean() > .99 and (n[good] > 0).any() and (n[good] < 0).any()
    assert (t[n != 0] >= 1).all() and (t[..., 0] <= t[..., 1]).all() and not t[n == 0].any(); s, x, y, p = streetloom.event_list(n, t); assert len(s) == np.abs(n.astype(int)).sum() and (np.diff(s) >= 0).all() and 0 <= s[0] and s[-1] <= .0501 and ((n[y, x] > 0) == (p == 1)).all()
def test_the_same_twice_and_on_both_devices():
    pytest.importorskip("torch"); cams = [dict(x=1.2, exposure="auto", noise=True), dict(FISH, noise=True, exposure="auto")]; make = lambda d: run(cams, worlds=2, outputs=streetloom.IMAGES, device=d, weather=["night_rain", "clear"], lidar=["vlp16"], radar="front")
    envs = [make("cpu"), make("cpu"), make("cuda")]; a, b, c = (e.step()[0] for e in envs)
    for n in a:
        for x, y, z in zip(*(v if isinstance(v, list) else [v] for v in (a[n], b[n], c[n]))): assert np.array_equal(x, y), n; assert np.array_equal(x, z.cpu().numpy()), n
def test_bad_cameras():
    for bad in (dict(colour=1), dict(lens="nosuch"), dict(fov=180), dict(tone="nosuch"), dict(exposure="nosuch"), dict(lens="radial", k=(-1.5,), fov=120), dict(k=(1,)), dict(event_threshold=0)):
        with pytest.raises(ValueError): streetloom.make(cameras=[bad], **K)
    with pytest.raises(RuntimeError): streetloom.make(cameras=[dict(lens="kannala_brandt", k=(-.5,), fov=190)], **K)
def test_each_traffic_light_has_a_box_of_its_own():
    n = 0
    with streetloom.make(cameras=[dict(fov=60), dict(fov=60, yaw=50, lens="radial")], width=960, height=540, outputs=("semantic", "instance", "boxes"), lidar=dict(beams=64, steps=2048, lower=-5, upper=25), voxels=True, max_boxes=400, vehicles=10, pedestrians=5, device="cpu", auto_reset=False) as env:
        for seed in range(4):
            env.reset(seed=seed)
            for _ in range(8):
                [env.step(images=False) for _ in range(19)]; o = env.step()[0]; tag = o["lidar_tag"][0]; seen = {}
                for c in range(2):
                    s, ids = o["semantic"][0, c], o["instance"][0, c]; rows = [b for b in o["boxes"][0, c] if b[1] == 7]; assert len({b[0] for b in rows}) == len(rows)
                    assert {int(b[0]) for b in rows} == set(np.unique(ids[s == 7]).tolist())
                    for b in rows:
                        y, x = np.nonzero((ids == int(b[0])) & (s == 7)); assert [x.min(), y.min(), x.max() + 1, y.max() + 1] == b[2:6].tolist() and len(x) == b[6]      # the box is that of the light in `instance`
                        assert np.allclose(b[14:17], (.32, .52, 1.2), atol=.1) and b[4] - b[2] <= b[9] - b[7] + 1; seen[int(b[0])] = b[11:14]; n += 1
                        if b[6] > 400 and b[2] > 0 and b[3] > 0 and b[4] < 960 and (s[int(b[3]):int(b[5]), int(b[2]):int(b[4])] == 9).mean() < .1: assert b[6] > .45 * (b[4] - b[2]) * (b[5] - b[3])      # and hardly anything else is in it, unless leaves hang in front
                p = o["lidar"][0]; hit = tag[:, 0] == 7
                for i in np.unique(tag[hit, 1]):
                    if int(i) in seen: at = p[hit & (tag[:, 1] == i)][:, :3] + [0, 0, 1.9]; assert (np.abs(np.linalg.norm(at - seen[int(i)], axis=1)) < .9).all()      # the LiDAR calls it by the same number
    assert n > 60

def test_own_car_is_seen_from_behind():
    def cars(**k):
        with streetloom.make(cameras=[dict(x=-7.6, z=2.9, pitch=-7, fov=68)], width=320, height=180, device="cpu", vehicles=0, pedestrians=0, outputs=("rgb", "semantic"), **k) as e: return (np.array(e.reset(seed=1)["semantic"][0, 0])[90:, 100:220] == 14).mean()
    assert cars() < .05 and cars(own_car=True) > .25

def test_a_camera_can_leave_the_car():
    env = run([dict(x=1.4, z=1.6, fov=60)], outputs=("rgb", "depth", "semantic"), own_car=True); home = copy(env.look()); e = env.world(0).ego; n = env.steps.copy()
    env.fly_to((e.x, e.y, e.z + 60), pitch=-90); up = copy(env.look()); assert abs(np.median(up["depth"][0, 0]) - 60) < 3 and up["semantic"][0, 0, 172:188, 314:326].astype(int).min() >= 13       # its own car lies below
    env.fly_to((e.x - 12 * np.cos(e.yaw), e.y - 12 * np.sin(e.yaw), e.z + 3), at=(e.x, e.y, e.z + .8)); assert (env.look()["semantic"][0, 0, 170:190, 310:330] >= 13).mean() > .9 and (env.steps == n).all()
    env.fly_to(); back = copy(env.look()); assert all(alike(home[k], back[k]) > .999 for k in home)
    with pytest.raises(ValueError): env.fly_to((1, 2))
    env.close()
def test_moving_a_camera_leaves_the_drive_alone():
    a, b = (run([dict(x=1.4)], steps=5) for _ in range(2)); e = b.world(0).ego; b.fly_to((e.x, e.y, 50), pitch=-60); [(a.step(images=False), b.step()) for _ in range(20)]; assert (a.world(0).actors == b.world(0).actors).all(); b.fly_to()
    assert alike(np.array(a.step()[0]["rgb"]), np.array(b.step()[0]["rgb"])) > .98; a.close(); b.close()

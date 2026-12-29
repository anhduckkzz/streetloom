"""What a real lens adds: blur, flare, drops, and the noise that comes after them. Needs a GPU with mesh shaders."""
import numpy as np, pytest
import streetloom

K = dict(device="cpu", auto_reset=False, width=640, height=360, vehicles=40)
A = dict(x=1.5, z=1.5, fov=70.)
def run(cams, steps=30, seed=4, **k):
    env = streetloom.make(cameras=cams, **{**K, **k}); o = env.reset(seed=seed)
    for i in range(steps): o = env.step(images=i == steps - 1)[0]
    o = {n: [np.array(a) for a in v] if isinstance(v, list) else np.array(v) for n, v in o.items()}; c = env.camera_list; env.close(); return o, c
def gap(a, b): return np.abs(a.astype(int) - b.astype(int)).max(-1)

def alike(a, b): return (gap(a, b) == 0).mean() > .998   # where a view lies in the shared image changes a few slivers of triangles

def test_labels_stay_and_pictures_repeat():
    full = {**A, "shutter": .02, "flare": 1., "drops": 1., "noise": True}; a, _ = run([A, full], worlds=2, weather="rain", outputs=("rgb", "depth", "semantic", "instance", "flow")); b, _ = run([A, full], worlds=2, weather="rain", outputs=("rgb", "depth", "semantic", "instance", "flow"))
    for n in a:
        if isinstance(a[n], np.ndarray): assert np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == "f"), n
    for n in ("depth", "semantic", "instance"): assert (a[n][:, 0] == a[n][:, 1]).mean() > .999, n
    assert (gap(a["rgb"][:, 0], a["rgb"][:, 1]) > 3).mean() > .1
def test_company_and_outputs_do_not_matter():
    """The effects ask for depth and motion themselves, and share their memory between cameras of any size."""
    one = {**A, "shutter": .03, "drops": 1.}; big = {**one, "width": 900, "height": 500}; a, _ = run([one], weather="rain", outputs=("rgb",)); b, _ = run([one, big, dict(A, lens="equidistant", fov=190., shutter=.03)], weather="rain", outputs=("rgb",))
    assert set(k for k in a if k in streetloom.IMAGES) == {"rgb"} and (gap(a["rgb"][0, 0], b["rgb"][0][0]) <= 2).mean() > .99
def test_blur_follows_the_motion():
    o, _ = run([A, {**A, "shutter": .05}], steps=0); assert alike(o["rgb"][0, 0], o["rgb"][0, 1])   # nothing has moved yet
    o, _ = run([A, {**A, "shutter": .025}, {**A, "shutter": .05}], outputs=("rgb", "flow", "depth")); p = o["rgb"][0].astype(float).mean(-1); v = np.hypot(*np.moveaxis(o["flow"][0, 0], -1, 0)); fast, still = v > 6, v < .3; assert fast.mean() > .02 and still.mean() > .05
    rough = lambda q: np.abs(np.diff(q, axis=1))[:, :][fast[:, 1:]].mean(); assert rough(p[2]) < rough(p[1]) < rough(p[0]) * .95; assert abs(p[2].mean() - p[0].mean()) < 1.5
    calm = np.ones_like(still); pad = np.pad(v, 64, mode="edge")
    for dy in (-64, -32, 0, 32, 64):
        for dx in (-64, -32, 0, 32, 64): calm &= pad[64 + dy:64 + dy + 360, 64 + dx:64 + dx + 640] < 6
    if (calm & still).any(): assert np.median(np.abs(p[2] - p[0])[calm & still]) <= 1
def test_drops_come_with_the_rain():
    cams = [A, {**A, "drops": .3}, {**A, "drops": 1.}]; o, _ = run(cams, weather="cloudy"); assert alike(o["rgb"][0, 0], o["rgb"][0, 2])
    o, _ = run(cams, weather="storm"); r = o["rgb"][0]; few, many = [(gap(r[0], r[i]) > 6).mean() for i in (1, 2)]; assert .002 < few < many < .4
def test_flare_needs_the_sun():
    turn = [dict(A, yaw=float(y), pitch=float(p)) for y in range(0, 360, 60) for p in (10, 40)]; best = 0
    for seed in range(3):
        o, _ = run([c for t in turn for c in (t, {**t, "flare": 1.})], seed=seed, steps=1, width=320, height=180); r = o["rgb"][0].astype(int); d = r[1::2] - r[::2]; m = d.mean((1, 2, 3)); assert (d < -1).mean() < .002 and np.sort(m)[len(m) // 2] < .5; best = max(best, m.max())
    assert best > 2
    o, _ = run([A, {**A, "flare": 1.}], weather="night"); assert alike(o["rgb"][0, 0], o["rgb"][0, 1])
def test_noise_is_not_blurred():
    o, _ = run([A, {**A, "noise": (.03, .01)}, {**A, "noise": (.03, .01), "shutter": .05}]); r = o["rgb"][0].astype(float); sky = o["semantic"][0, 0] == 11; assert sky.mean() > .03
    rough = [np.abs(np.diff(q - r[0], axis=1))[sky[:, 1:] & sky[:, :-1]].mean() for q in r]; assert rough[1] > 2 and .7 < rough[2] / rough[1] < 1.3
def test_wide_lens():
    f = dict(A, lens="equidistant", fov=170., width=600, height=600); o, _ = run([f, {**f, "shutter": .03, "drops": 1.}], weather="rain", width=600, height=600); a, b = o["rgb"][0]; assert not a[0, 0].any() and not b[0, 0].any() and (gap(a, b) > 6).mean() > .01
def test_wrong_settings():
    for bad in (dict(shutter=-1), dict(flare=-.1), dict(drops=float("nan"))):
        with pytest.raises(ValueError): streetloom.make(cameras=[{**A, **bad}], **K)

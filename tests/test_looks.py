"""Whole cameras by name, and what they are made of: softness and colour fringes of the lens, a sensor with one colour per pixel, sharpening and JPEG. Needs a GPU with mesh shaders."""
import io
import numpy as np, pytest
import streetloom
from streetloom import LOOKS

K = dict(device="cpu", auto_reset=False, width=640, height=360, vehicles=40); A = dict(x=1.5, z=1.5, fov=70.); LABELS = ("depth", "semantic", "instance")
def run(cams, steps=20, seed=4, **k):
    env = streetloom.make(cameras=cams, **{**K, **k}); o = env.reset(seed=seed)
    for i in range(steps): o = env.step(images=i == steps - 1)[0]
    o = {n: np.array(v) for n, v in o.items() if n in streetloom.IMAGES}; c = env.camera_list; env.close(); return o, c

@pytest.mark.parametrize("weather", ("clear", "night_rain"))
def test_labels_stay_and_pictures_repeat(weather):
    cams = [A, *(dict(A, look=n) for n in LOOKS)]; a, b = (run(cams, weather=weather)[0] for _ in range(2)); assert np.array_equal(a["rgb"], b["rgb"])
    for n in LABELS:
        for i in range(1, len(cams)): assert (a[n][0, 0] == a[n][0, i]).mean() > .999, (n, i)
    p = a["rgb"][0].astype(int)
    for i in range(1, len(cams)): assert np.abs(p[i] - p[0]).mean() > 1 and 25 < p[i].mean() < 215 and p[i].std() > 15, (list(LOOKS)[i - 1], p[i].mean(), p[i].std())
def test_jpeg_is_that_of_others():
    Image = pytest.importorskip("PIL.Image"); o, _ = run([A, *(dict(A, jpeg=q) for q in (20, 50, 90))]); p = o["rgb"][0]; lost = []
    for mine, q in zip(p[1:], (20, 50, 90)):
        f = io.BytesIO(); Image.fromarray(p[0]).save(f, "JPEG", quality=q, subsampling=2); theirs = np.array(Image.open(f)).astype(int); gone = np.abs(theirs - p[0]).mean(); lost.append(gone); assert np.abs(theirs - mine).mean() < .45 * gone and abs(np.abs(mine.astype(int) - p[0]).mean() / gone - 1) < .15
    assert lost[0] > lost[1] > lost[2]
def test_parts_do_what_they_say():
    o, _ = run([A, dict(A, soft=1.), dict(A, soft=2.), dict(A, sharpen=1.), dict(A, fringe=4.), dict(A, bayer=True), dict(A, noise=True), dict(A, noise=True, bayer=True)]); p = o["rgb"][0].astype(float); y = p.mean(-1); rough = np.abs(np.diff(y, axis=2)).mean((1, 2))
    assert rough[2] < rough[1] < .8 * rough[0] and rough[3] > 1.2 * rough[0]; assert np.abs(y[1:4].mean((1, 2)) - y[0].mean()).max() < 2.5
    d = np.abs(p[4] - p[0]).mean(-1); h, w = d.shape; assert d[:h // 4, :w // 4].mean() > 2 * d[3 * h // 8:5 * h // 8, 3 * w // 8:5 * w // 8].mean()              # nothing happens in the middle
    flat = (o["semantic"][0, 0] == 11); flat[:, 1:] &= flat[:, :-1]; flat[1:] &= flat[:-1]; assert np.abs(p[5] - p[0])[flat].mean() < 1.5 < np.abs(p[5] - p[0])[~flat].mean()   # only detail suffers
    a, b = p[6] - p[0], p[7] - p[5]; near = lambda q: np.corrcoef(q[:, 1:, 1][flat[:, 1:]], q[:, :-1, 1][flat[:, 1:]])[0, 1]; assert abs(near(a)) < .1 < near(b)     # the noise of neighbours hangs together
def test_own_settings_win_and_one_look_for_all():
    _, c = run([A, dict(A, look="phone", jpeg=0), dict(A, soft=.2)], look="dashcam", steps=1); assert c[0]["bayer"] and c[0]["jpeg"] == LOOKS["dashcam"]["jpeg"] and not c[1]["bayer"] and c[1]["jpeg"] == 0 and c[2]["soft"] == .2
def test_wide_lens():
    f = dict(A, lens="equidistant", fov=170., width=600, height=600); o, _ = run([f, dict(f, soft=1., fringe=2., bayer=True, sharpen=.5, noise=True)], width=600, height=600); a, b = o["rgb"][0]; assert not a[0, 0].any() and not b[0, 0].any() and (np.abs(a.astype(int) - b).max(-1) > 6).mean() > .05
def test_wrong_settings():
    for bad in (dict(look="film"), dict(jpeg=101), dict(jpeg=.5), dict(soft=-1), dict(fringe=20), dict(sharpen=float("nan"))):
        with pytest.raises(ValueError): streetloom.make(cameras=[{**A, **bad}], **K)

def test_traffic_lights_have_the_colours_of_real_ones():
    """By day a red lens is red and not pink, and a green one has as much blue as real LEDs, which a camera sees as turquoise."""
    import numpy as np, streetloom
    with streetloom.make(map="city", cameras=[dict(x=1.5, z=1.5, fov=60)], width=1280, height=720, device="cpu", outputs=("rgb", "semantic"), auto_reset=False, vehicles=0, pedestrians=0) as env:
        for color in ("red", "green"):
            env.reset(seed=4); w = env.world(); w.ego.tune(ignore_lights=True)
            for _ in range(300):
                n = w.light_ahead()
                if n is not None: w.set_light(n, color)
                o = env.step(images=True)[0]
                if 8 < o["ego"][0][10] < 14: break
            p = np.asarray(o["rgb"][0][0]).astype(int)[np.asarray(o["semantic"][0][0]) == 7]; p = p[(p.max(1) > 190) & (p.max(1) - p.min(1) > 60) & (p.argmax(1) == (0 if color == "red" else 1))]; r, g, b = p.mean(0)
            assert len(p) > 25 and (r - g > 110 and r - b > 110 if color == "red" else g - r > 70 and b - r > 50), (color, len(p), r, g, b)

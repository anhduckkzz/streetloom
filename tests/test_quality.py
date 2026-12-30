"""Three ways to work out light, and the same world in all of them. Needs a GPU with ray tracing."""
import numpy as np, pytest
import streetloom

def run(q, weather="clear", **k):
    env = streetloom.make(cameras=[dict(x=1.2, z=1.6, fov=70.)], width=480, height=270, device="cpu", auto_reset=False, quality=q, weather=weather, **k); o = env.reset(seed=3)
    for i in range(12): o = env.step(images=i == 11)[0]
    o = {n: np.array(v) for n, v in o.items() if n in streetloom.IMAGES}; env.close(); return o
@pytest.mark.parametrize("weather", ("clear", "night_rain"))
def test_labels_are_the_same_and_pictures_alike(weather):
    o = {q: run(q, weather, passes=8) for q in streetloom.QUALITIES}; a = o["fast"]
    for q, b in o.items():
        for n in ("depth", "semantic", "instance"): assert (a[n] == b[n]).mean() > .999, (q, n)
    small = lambda p: p[0, 0].astype(float)[:264].reshape(33, 8, 60, 8, 3).mean((1, 3)).ravel(); assert np.corrcoef(small(o["photo"]["rgb"]), small(a["rgb"]))[0, 1] > .85 and np.abs(small(o["photo"]["rgb"]) - small(a["rgb"])).mean() < 25
@pytest.mark.parametrize("q", streetloom.QUALITIES)
def test_pictures_repeat(q): a, b = run(q, passes=4), run(q, passes=4); assert all(np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == "f") for n in a)
def test_wrong_names():
    with pytest.raises(ValueError): run("best")
    with pytest.raises(ValueError): run("photo", passes=0)

"""Inertial unit, satellite receiver, wheel speeds, the ego's suspension and wheels, and the rolling shutter of cameras. All but the last need no GPU."""
import math
import numpy as np, pytest
import streetloom
from streetloom.sensors import Gnss, Inertial, Wheels, readings

K = dict(cameras=None, device="cpu", auto_reset=False, vehicles=20, pedestrians=10, outputs=("rgb",)); ALL = ["imu", "inertial", "gnss", "wheels"]
def drive(steps=200, seed=3, sensors=ALL, act=None, **k):
    env = streetloom.make(sensors=sensors, **{**K, **k}); o = env.reset(seed=seed); out = [o]
    for i in range(steps): out.append(env.step(act)[0])
    return env, {n: np.stack([np.array(o[n]) for o in out])[:, 0] for n in (*(sensors if isinstance(sensors, list) else sensors), "ego")}

def test_they_follow_the_car():
    env, o = drive(400); a, b = o["inertial"], o["imu"]; assert np.abs(a[:, :2] - b[:, :2]).mean(0).max() < .25 and np.abs(a[1:, 5] - b[1:, 2]).mean() < .02 and abs(a[:, 2].mean() - 9.81) < .2
    e, g, w = o["ego"], o["gnss"], o["wheels"]; off = np.linalg.norm(g[:, :2] - e[:, :2], axis=1); assert .05 < off.mean() < 7 and np.abs(np.hypot(g[:, 3], g[:, 4]) - np.hypot(e[:, 3], e[:, 13])).mean() < .4 and np.allclose(np.unique(g[:, 6]), (0, .05))
    assert np.abs(w[:, :4].mean(1) - e[:, 3]).mean() < .25 and np.abs(w[:, 4] - e[:, 5]).max() < .02; env.close()
def test_the_same_seed_gives_the_same_errors():
    (a, x), (b, y), (c, z) = (drive(60, seed=s) for s in (3, 3, 4))
    for n in ALL: assert np.array_equal(x[n], y[n]) and not np.array_equal(x[n], z[n])
    for e in (a, b, c): e.close()
def test_without_errors_they_are_exact():
    env, o = drive(100, sensors={"gnss": Gnss(0., noise=0., speed_noise=0., rate=20), "inertial": Inertial((0, 0), (0, 0), (0, 0)), "wheels": Wheels(10 ** 7, 0., 0.)}, tyres=False); assert np.abs(o["gnss"][:, :2] - o["ego"][:, :2]).max() < 1e-3 and np.abs(o["wheels"][:, 2:4].mean(1) - o["ego"][:, 3]).max() < 1e-3; env.close()
def test_no_satellites_in_a_tunnel():
    env = streetloom.make(map="region", sensors=["gnss"], **K); env.reset(seed=1); found = None
    for l in env.map.lanes.values():
        p = np.asarray(l["points"]); q = p[len(p) // 2]; yaw = math.atan2(*(p[len(p) // 2] - p[len(p) // 2 - 1])[[1, 0]]); env.world().ego.place(float(q[0]), float(q[1]), yaw, 0.)
        if readings(env)["covered"]: found = q; break
    assert found is not None; before = env.step([[0., 0.]])[0]["gnss"][0]; env.close(); assert before[6] > 0 or np.isinf(before[6])
def test_brakes_lock_only_without_aids():
    most = []
    for aids in (True, False):
        env = streetloom.make(driver_aids=aids, **K); env.reset(seed=2); env.world().clear(); env.world().ego.set_speed(20.); slip = []; full = readings(env)["load"].sum()
        for _ in range(30):
            env.step([[-1., 0.]]); r = readings(env); v = env.world().ego.speed
            if v > 5: slip.append(1 - r["speed"].min() / v)
        most.append(max(slip)); assert 1e4 < full < 2e4; env.close()
    assert most[0] < .4 and most[1] > .95
def test_a_rolled_car_has_a_proper_frame():
    from streetloom.dataset import turned
    for bank in (0., .3, -.9, 1.5, -2.2, 3.):
        R = turned(.7, .05, bank); assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) > .99
        if abs(bank) > 1: assert abs(math.atan2(R[2, 1], R[2, 2]) - math.copysign(abs(bank) - 1 + math.pi / 4, bank)) < .01
def test_a_rolling_shutter_leans_what_stands():
    """Turning on the spot, nearly: the top rows are read earlier, so what stands leans, and the middle stays. Without motion nothing changes."""
    A = dict(x=1.5, z=1.5, yaw=90., fov=70.); k = {**K, "cameras": [A, dict(A, readout=.02), dict(A, readout=0.)], "width": 640, "height": 360, "outputs": ("rgb", "flow", "semantic")}
    env = streetloom.make(**k); env.reset(seed=4); env.world().ego.set_speed(12.)
    for _ in range(12): o = env.step([[.3, 0.]])[0]
    p = np.array(o["rgb"][0]).astype(float).mean(-1); f = np.array(o["flow"][0, 0])[..., 0]; assert np.abs(o["rgb"][0, 0].astype(int) - o["rgb"][0, 2]).mean() < .01 and (o["semantic"][0, 0] == o["semantic"][0, 1]).mean() > .999 and np.abs(f).max() > 10
    def shift(rows):  # how far the picture has moved there, by the best match
        a, b = p[0][rows, 60:-60], p[1][rows]; return min(range(-20, 21), key=lambda d: np.abs(b[:, 60 + d:b.shape[1] - 60 + d] - a).mean())
    for rows in (slice(20, 40), slice(320, 340)):
        mid = (rows.start + rows.stop) / 2; want = np.median(f[rows]) * (mid / 360 - .5) * .02 / env.dt; assert abs(shift(rows) - want) < 1.6 + .3 * abs(want), (shift(rows), want)
    assert np.abs(p[1] - p[0])[175:185].mean() < 2; env.close()

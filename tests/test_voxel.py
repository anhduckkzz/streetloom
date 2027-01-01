"""Voxels against LiDAR, depth and geometry. Needs a GPU with ray tracing."""
import numpy as np, pytest
import streetloom
from streetloom import voxel

@pytest.fixture(scope="module")
def drive():
    env = streetloom.make(worlds=2, cameras="surround", width=480, height=270, lidar=dict(x=0, z=1.9, range=60, steps=2048, lower=-30, upper=30), voxels=True, device="cpu", auto_reset=False); env.reset(seed=2); [env.step(images=False) for _ in range(40)]; yield env, env.step()[0]; env.close()
def test_shape(drive):
    env, o = drive; assert o["voxel"].shape == o["voxel_instance"].shape == (2, 200, 200, 16) and o["voxel"].dtype == np.uint8; assert ((o["voxel"] == 0) == (o["voxel_instance"] == 0))[o["voxel"] == 0].all(); assert set(np.unique(o["voxel"])) <= {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 20, 21, 22, 28}
def test_every_lidar_point_is_in_a_filled_cube(drive):
    env, o = drive
    for w in range(2):
        p, t = o["lidar"][w], o["lidar_tag"][w]; hit = p[:, 3] > 0; f = (p[hit, :3] + [0, 0, 1.9] - [-40, -40, -1]) / .4; ok = ((f > .01) & (f < np.array([200, 200, 16]) - .01)).all(1); i, t = np.floor(f[ok]).astype(int).T, t[hit][ok]; v, k = o["voxel"][w][tuple(i)], o["voxel_instance"][w][tuple(i)]
        assert len(v) > 30000 and (v > 0).mean() > .99 and (v == np.where(t[:, 0] == 24, 1, t[:, 0])).mean() > .93; car = t[:, 0] == 14; assert car.sum() > 100 and (k[car] == t[car, 1]).mean() > .9
def test_road_is_under_the_car_and_the_car_is_not_there(drive):
    _, o = drive; assert (o["voxel"][:, 97:103, 98:102, 2] == 1).all() and (o["voxel"][:, 97:103, 98:102, 3:7] == 0).all()
def test_the_car_is_there_when_asked_for():
    grid = dict(x=(-6, 6), y=(-3, 3), z=(-1, 3), size=.2); out = []
    for own in (False, True): env = streetloom.make(cameras=None, voxels=dict(grid, own_car=own), device="cpu"); env.reset(seed=3); [env.step() for _ in range(20)]; o = env.step()[0]; out.append((o["voxel"][0].copy(), o["ego"].copy())); env.close()
    (a, e), (b, f) = out; new = b != a; assert (e == f).all() and not (a[20:40, 10:20, 7:] > 0).any() and set(np.unique(b[new])) <= {14} and new.sum() > 500
    x, y, z = np.nonzero(new); assert 3.5 < (np.ptp(x) + 1) * .2 < 5.6 and 1.6 < (np.ptp(y) + 1) * .2 < 2.5 and 1.2 < (np.ptp(z) + 1) * .2 < 2.1      # as long, wide and high as a car
def test_the_same_again(drive):
    env, o = drive; a = {k: o[k].copy() for k in ("voxel", "voxel_instance")}; b = env._look(); assert all((a[k] == b[k]).all() for k in a)
def test_labels_of_occ3d(drive):
    _, o = drive; q = voxel.occ3d(o["voxel"]); assert ((q == 17) == (o["voxel"] == 0)).all() and (q[o["voxel"] == 14] == voxel.OCC3D.index("car")).all() and (q[o["voxel"] == 1] == voxel.OCC3D.index("driveable_surface")).all()
def test_what_cameras_see(drive):
    env, o = drive; s = voxel.seen(env, o); assert .1 < s.mean() < .9; f = o["voxel"][0] > 0; assert s[f].mean() < s[~f].mean()   # much of what is filled is hidden behind the first wall
    assert s[110:115, 99:101, 6].all() and not s[100, 100, 3]         # the air ahead at the height of the front camera is seen, that inside the car is not
def test_half_the_size_is_the_same_world():
    a, b = (streetloom.make(cameras=None, voxels=dict(size=s), device="cpu") for s in (.4, .2)); a, b = ((e.reset(seed=3)["voxel"][0] > 0, e.close())[0] for e in (a, b)); b = b.reshape(200, 2, 200, 2, 16, 2).any((1, 3, 5)); assert b.any((0, 1)).sum() > 12 and (a == b).mean() > .99 and (b & ~a).sum() < .02 * a.sum()   # more than 4 million cubes
def test_other_grids_and_mistakes():
    env = streetloom.make(cameras=None, voxels=dict(x=(0, 20), y=(-5, 5), z=(-.5, 3.5), size=.25), device="cpu", vehicles=5, pedestrians=5); o = env.reset(seed=1); assert o["voxel"].shape == (1, 80, 40, 16) and (o["voxel"][0, 30:, :, 2 - 1:3] == 1).any(); env.close()
    for bad, what in ((dict(x=(0, 1), size=.3), "whole number"), (dict(edge=1), "unknown voxel setting"), (dict(size=.01), "268 million")):
        with pytest.raises((ValueError, RuntimeError), match=what): streetloom.make(cameras=None, voxels=bad, device="cpu")
def test_on_the_gpu():
    pytest.importorskip("torch"); made = dict(worlds=2, cameras="front", width=160, height=90, voxels=dict(x=(-10.2, 9.9), y=(-9.9, 9.9), z=(-.9, 1.8), size=.3)); a, b = (streetloom.make(device=d, **made) for d in ("cpu", "cuda")); p, q = a.reset(seed=4), b.reset(seed=4)   # 67 x 66 x 9: not a multiple of 4
    assert q["voxel"].is_cuda and all((q[k].cpu().numpy() == p[k]).all() for k in ("voxel", "voxel_instance")) and p["voxel"].any((1, 2, 3)).all(); a.close(); b.close()

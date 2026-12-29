"""Outlines and the lane map against what they must show. Needs a GPU with mesh shaders for the last ones."""
import os, numpy as np, pytest
import streetloom
from streetloom import control

HILLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "maps", "hills.xodr")
K = dict(device="cpu", auto_reset=False, width=640, height=360, vehicles=0, pedestrians=0)

def test_outline_of_a_box():
    p = np.zeros((2, 90, 120, 3), np.uint8); p[1, 30:60, 40:80] = 200; e = streetloom.edges(p); assert e.shape == (2, 90, 120) and e.dtype == np.uint8 and set(np.unique(e)) == {0, 255} and not e[0].any()
    y, x = np.nonzero(e[1]); assert 28 <= y.min() <= 30 and 59 <= y.max() <= 61 and 38 <= x.min() <= 40 and 79 <= x.max() <= 81; assert not e[1, 34:56, 44:76].any(); assert (np.count_nonzero(e[1, 40:50], axis=1) == 2).all()   # one pixel thin
def test_weak_lines_need_a_strong_one():
    p = np.zeros((40, 200, 3), np.uint8); p[20:, :, :] = np.linspace(90, 20, 200)[None, :, None]; assert streetloom.edges(p, .06, .2)[:, 10:190].any(0).sum() > streetloom.edges(p, .2, .2)[:, 10:190].any(0).sum() + 20; assert not streetloom.edges(p // 4, .2, .3).any()
def test_tensors_give_the_same():
    torch = pytest.importorskip("torch"); p = np.random.default_rng(1).integers(0, 255, (3, 60, 80, 3), np.uint8); a, b = streetloom.edges(p), streetloom.edges(torch.from_numpy(p)); assert b.dtype == torch.uint8 and (a != b.numpy()).mean() < 1e-3
def test_edges_refuses_nonsense():
    with pytest.raises(ValueError): streetloom.edges(np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError): streetloom.edges(np.zeros((4, 4, 3), np.uint8), .5, .1)

@pytest.mark.parametrize("map", [None, HILLS])
def test_lane_map_lies_on_the_road(map):
    env = streetloom.make(cameras=[dict(x=1.5, z=1.6, fov=80.), dict(x=1.5, z=1.6, lens="equidistant", fov=180.)], map=map, **K); right = whole = 0
    for seed in range(4):
        env.reset(seed=seed)
        for _ in range(20): o = env.step(images=_ == 19)[0]
        lines = env.lanes(radius=50); assert lines and {l["kind"] for l in lines} <= set(control.KINDS) and all(l["points"].shape[1] == 3 and np.hypot(*l["points"][:, :2].T).max() <= 51 for l in lines)
        d = min(np.hypot(*l["points"][:, :2].T).min() for l in lines if l["kind"] in ("centre", "way")); assert d < 1.6   # the car drives along one of them
        near = [dict(l, points=l["points"][np.hypot(*l["points"][:, :2].T) < 25]) for l in lines]
        for c, s in zip(env.camera_list, (o["semantic"][0, 0], o["semantic"][0, 1])): p = streetloom.draw_lanes(c, [l for l in near if len(l["points"]) > 1], kinds=("centre", "way", "divider", "middle")).any(-1); right += np.isin(s[p], (1, 24)).sum(); whole += p.sum()
    assert whole > 2000 and right / whole > .93; env.close()
def test_borders_come_once_and_plan():
    env = streetloom.make(cameras=None, lidar=None, **{k: v for k, v in K.items() if k not in ("width", "height")}); env.reset(seed=2); lines = env.lanes(radius=60); kinds = [l["kind"] for l in lines]; assert {"centre", "divider", "middle", "edge", "way", "crossing", "stop"} <= set(kinds)
    middle = [np.round(l["points"][:, :2], 1) for l in lines if l["kind"] in ("divider", "middle")]; seen = [tuple(p) for l in middle for p in l[1:-1]]; assert len(seen) == len(set(seen))
    p = streetloom.lane_plan(lines, 256, 40); assert p.shape == (256, 256, 3) and .01 < p.any(-1).mean() < .6
    with pytest.raises(RuntimeError): env.lanes(world=3)
    env.close()

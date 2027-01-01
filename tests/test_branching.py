"""Saving, restoring and branching worlds."""
import numpy as np, pytest
import streetloom
from streetloom import scenario
from streetloom.branching import closest

SEEN = []
SMALL = dict(vehicles=30, pedestrians=20, device="cpu", auto_reset=False)
def same(a, b, keys=None):
    for k in keys or a:
        for x, y in zip(a[k], b[k]) if isinstance(a[k], list) else [(a[k], b[k])]: assert np.array_equal(x, y, equal_nan=True), k
def nearly(name, v):
    """All worlds of an observation alike: exactly, or for pictures but for a few pixels at edges."""
    for w in v[1:]: assert np.array_equal(v[0], w) if name not in (*streetloom.IMAGES, "lidar") else (np.abs(v[0].astype(float) - w) <= (1e-4 if name == "lidar" else 2)).mean() > .998, name
def copied(o): return {k: v.copy() for k, v in o.items()}
def drive(env, n, actions=None): return [copied(env.step(actions if actions is None else actions[i], images=False)[0]) for i in range(n)]

def test_the_same_again():
    rng = np.random.default_rng(3); acts = rng.uniform(-.6, .6, (60, 1, 2))
    with streetloom.make(cameras=None, **SMALL) as env:
        env.reset(seed=4); drive(env, 40); now = env.save(); start = copied(env._look()); a = drive(env, 60, acts); s = env.steps.copy(); drive(env, 30)
        same(start, env.restore(now)); assert env.steps[0] == 40; b = drive(env, 60, acts); assert (env.steps == s).all(); [same(x, y) for x, y in zip(a, b)]
        env.restore(now); c = drive(env, 60); assert not np.array_equal(a[-1]["ego"], c[-1]["ego"])
def test_branches_stay_together_until_they_differ():
    with streetloom.make(worlds=6, cameras=None, **SMALL) as env:
        env.reset(seed=1); drive(env, 50); o = env.branch(2); assert all(np.array_equal(o["ego"][2], e) for e in o["ego"]); act = np.full((6, 2), np.nan); act[4:] = -1., 0.
        for o in drive(env, 60, [act] * 60): assert all(np.array_equal(o["objects"][i], o["objects"][0]) for i in range(4)) and np.array_equal(o["ego"][4], o["ego"][5])
        assert o["ego"][4, 3] < o["ego"][0, 3] or o["ego"][0, 3] < .1; assert not np.array_equal(o["ego"][0], o["ego"][4])
def test_pictures_are_the_same_too():
    with streetloom.make(worlds=3, cameras="front", width=320, height=180, lidar=dict(name="vlp16", real=True), outputs=("rgb", "depth", "instance", "flow"), weather="rain", **SMALL) as env:
        env.reset(seed=2); [env.step() for _ in range(20)]; o = copied(env.branch(1)); [nearly(k, v) for k, v in o.items()]; now = env.save(0); a = [copied(env.step()[0]) for _ in range(4)]
        [nearly(k, v) for k, v in a[-1].items()]
        env.restore(now, [0, 1, 2]); [same(x, env.step()[0]) for x in a]
@pytest.mark.parametrize("name", [f.__name__ for f in scenario.ALL])
def test_what_a_scenario_has_planned_comes_along(name):
    with streetloom.make(worlds=3, cameras=None, scenario=name, **SMALL) as env:
        env.reset(seed=11); drive(env, 30); now = env.save(0); a = [o["objects"][0] for o in drive(env, 160)]; env.restore(now, [0, 1, 2]); assert env.world(1).story == env.world(0).story
        for x, o in zip(a, drive(env, 160)): assert all(np.array_equal(x, v) for v in o["objects"]), name
def test_plans_are_not_shared():
    log = []
    def counts(world, rng):
        n = [0]; mine = world.car(ahead=25, speed=5)
        def act(): n[0] += 1; log.append((world.index, mine.world.index, n[0], float(rng.random())))
        world.when(lambda w: w.seconds >= .5 * (n[0] + 1), act, again=True)
    with streetloom.make(worlds=2, cameras=None, scenario=counts, **SMALL) as env:
        env.reset(seed=0); log.clear(); drive(env, 12); assert [x[:3] for x in log] == [(0, 0, 1), (1, 1, 1)]; env.branch(0); log.clear(); drive(env, 10); (a, b) = log; assert a[:3] == (0, 0, 2) and b[:3] == (1, 1, 2) and a[3] == b[3]
def test_what_if():
    with streetloom.make(worlds=4, cameras=None, **SMALL) as env, streetloom.make(worlds=4, cameras=None, **SMALL) as plain:
        for e in (env, plain): e.reset(seed=6); drive(e, 60)
        seen = []; policy = lambda obs: (seen.append(obs["ego"].shape), [[0., 0.]])[1]; opts = {"brake": (-1, 0), "right": (0, -.6), "as usual": None, "again": None, "asked": policy, "steps": [(.2, 0), (-1, 0)]}
        out = env.what_if(opts, seconds=4, world=1); assert [o.name for o in out] == list(opts); by = {o.name: o for o in out}; assert by["as usual"].numbers() | dict(name="") == by["again"].numbers() | dict(name=""); assert np.array_equal(by["again"].path, by["as usual"].path); assert set(seen) == {(1, 15)}
        assert by["brake"].metres < by["as usual"].metres or by["as usual"].metres < 1; assert by["right"].ended and by["right"].seconds < 4; assert len(by["brake"].path) == round(by["brake"].seconds / env.dt)
        for x, y in zip(drive(env, 80), drive(plain, 80)): same(x, y)      # it left no trace
        with pytest.raises(ValueError, match="for each step"): env.what_if([(1, 2, 3)])
        with pytest.raises(ValueError, match="camera"): env.what_if([None], images=True)
def test_what_if_with_pictures():
    with streetloom.make(cameras="front", width=160, height=96, outputs=("rgb",), **SMALL) as env:
        env.reset(seed=6); [env.step() for _ in range(10)]; now = env._look()["rgb"].copy(); a, b = env.what_if([None, (-1, 0)], seconds=.5, images=True); assert len(a.pictures) == 11 and np.array_equal(a.pictures[0], b.pictures[0]) and np.array_equal(a.pictures[0], now[0, 0]); assert np.array_equal(env._views["rgb"], now); assert np.array_equal(env.step()[0]["rgb"][0, 0], a.pictures[1])
def test_recordings_with_branches(tmp_path):
    f = tmp_path / "a.lsr"
    with streetloom.make(worlds=2, cameras=None, scenario="cut_in", **SMALL) as env:
        env.reset(seed=3); old = env.save(); o = env.record(f); want = [o["ego"]]; now = [None]
        for i in range(120):
            if i == 30: now = env.save(1)
            if i == 60: env.what_if([None, (-1, 0)], seconds=1)
            if i == 70: want[-1] = env.restore(now, [0, 1])["ego"]      # as after a reset, this is what is seen
            want.append(env.step([[.1, 0.], [np.nan, np.nan]])[0]["ego"].copy())
        with pytest.raises(ValueError, match="before the recording"): env.restore(old)
        env.stop_recording()
    with streetloom.Replay(f) as r: got = [o["ego"].copy() for o in r]
    assert len(got) == len(want) and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, want))
def test_moments_do_not_pile_up():
    with streetloom.make(cameras=None, **SMALL) as env, streetloom.make(cameras=None, **SMALL) as other:
        env.reset(seed=0); m = env.save()
        for _ in range(300): n = env.save()
        env.restore(m); assert n._number > 300
        with pytest.raises(ValueError, match="another simulator"): other.restore(m)
        number = n._number; del n
        with pytest.raises(RuntimeError, match="gone"): env._put_back(number, 0)
        with pytest.raises(IndexError): env.save(1)
    del m      # after its simulator
def test_distance_between_cars():
    o = np.zeros((3, 2, 8), np.float32); o[0, 0] = 1, 10, 0, 0, 0, 4.6, 1.9, 1; o[1, 0] = 1, 3, .5, .3, 0, 4.6, 1.9, 1; d = closest(o); assert abs(d[0] - 5.4) < 1e-5 and d[1] == 0 and np.isinf(d[2])
def test_from_afar():
    from streetloom import remote
    with remote.Server(port=0, token="t") as s, streetloom.connect(f"127.0.0.1:{s.port}", token="t", worlds=2, cameras="front", width=160, height=96, outputs=("rgb",), scenario="cut_in", vehicles=30, pedestrians=20, auto_reset=False) as env, streetloom.make(worlds=2, cameras="front", width=160, height=96, outputs=("rgb",), scenario="cut_in", **SMALL) as near:
        for e in (env, near): e.reset(seed=5); [e.step(images=False) for _ in range(20)]
        m, n = env.save(1), near.save(1); same(copied(env.restore(m, [0, 1])), near.restore(n, [0, 1])); assert (env.steps == 20).all(); same(env.step([[-1, 0], [0, .1]])[0], near.step([[-1, 0], [0, .1]])[0])
        opts = {"brake": (-1, 0), "none": None}; a, b = env.what_if(opts, seconds=1, images=True), near.what_if(opts, seconds=1, images=True); assert [x.numbers() for x in a] == [x.numbers() for x in b] and np.array_equal(a[0].path, b[0].path) and np.array_equal(a[1].pictures, b[1].pictures)
        same(env.step()[0], near.step()[0]); w = env.world(0); start = w.seconds; w.when(lambda x: x.seconds > start + .3, lambda: SEEN.append(1)); env.branch(0); [env.step(images=False) for _ in range(10)]; assert len(SEEN) == 2      # one in each world
        with pytest.raises(TypeError, match="function"): env.what_if([lambda o: 0])
        number = m._number; del m; env.save(0)
        with pytest.raises(RuntimeError, match="gone"): env._ask("restore", moment=number, worlds=[0])

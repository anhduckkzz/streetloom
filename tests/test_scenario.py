"""Scenarios, sliding tyres and recordings. Without cameras: nothing here touches the GPU."""
import math
import numpy as np, pytest
import streetloom
from streetloom import scenario as sc

K = dict(cameras=None, device="cpu", vehicles=24, pedestrians=20)
def run(env, n, act=None): return [env.step(act)[0] for _ in range(n)]

def test_place_and_steer():
    env = streetloom.make(auto_reset=False, **K); w = env.world(); c = w.car(ahead=30, speed=6, kind="van"); assert abs(c.ahead - 30) < 3 and c.speed == 6 and c.type == sc.KINDS.index("van")
    c.brake(5); run(env, 60); assert c.speed == 0 and int(c.lamps) & sc.BRAKE_LAMP; c.go_on(); run(env, 60); assert c.speed > 3
    with pytest.raises(ValueError): w.car(at=(1e7, 1e7, ), lane=0, kind="spaceship")
    with pytest.raises(ValueError): c.tune(colour=1)
    p = w.person(w.point(20, 5), w.point(20, 9), pace=1.); y = p.left; run(env, 20); assert p.kind == 2 and math.hypot(p.x - w.point(0)[0], 0) >= 0 and p.speed == pytest.approx(1); run(env, 100); assert p.speed == 0
    w.clear(); assert not w.cars() and not w.people(); run(env, 5); assert not w.cars(); env.close()

def test_every_scenario_runs_and_repeats():
    for s in sc.ALL + (sc.pick(),):
        a, b = (streetloom.make(worlds=3, scenario=s, tyres=True, auto_reset=False, **K) for _ in range(2)); a.reset(seed=4); b.reset(seed=4)
        for _ in range(150): x, y = a.step()[0], b.step()[0]; assert all(np.array_equal(x[k], y[k]) for k in x), s
        a.close(); b.close()

def test_hard_brake_ends_in_a_crash_for_who_does_not_look():
    env = streetloom.make(worlds=8, scenario=sc.broken_down, auto_reset=False, **K); env.reset(seed=1); hit = 0
    for _ in range(300):
        e = env._ego; _, _, _, _, i = env.step(np.stack([np.full(8, .3), np.clip(-.5 * e[:, 6] - 1.5 * e[:, 7], -1, 1)], 1)); hit |= i["flags"] & streetloom.HIT_VEHICLE
    assert np.count_nonzero(hit) >= 5; env.close()

def test_wet_roads_are_longer():
    def stop(**weather):
        env = streetloom.make(auto_reset=False, tyres=True, **K); env.world().clear(); env.set_weather(**weather); env.world().ego.set_speed(18); d = 0
        while env.world().ego.speed > 0: d += abs(env.step([[-1, 0]])[0]["ego"][0, 11])
        env.close(); return d
    dry, wet = stop(), stop(wet=1, rain=1); assert 15 < dry < 22 and wet > 1.4 * dry

@pytest.mark.parametrize("poses", [False, True])
def test_recording(tmp_path, poses):
    f = str(tmp_path / "a.lsr"); rng = np.random.default_rng(0)
    env = streetloom.make(worlds=2, scenario=sc.pick(), max_steps=70, weather="random", **K); env.reset(seed=9); kept = [env.record(f, poses=poses)]
    for i in range(160):
        if i == 30: env.set_weather("night", wet=1.)
        kept.append(env.step(None if i % 40 < 15 else rng.uniform(-.4, .6, (2, 2)))[0])
    env.close(); again = list(streetloom.Replay(f, poses=poses)); assert len(again) == len(kept)
    if not poses:
        for a, b in zip(kept, again): assert all(np.array_equal(a[k], b[k]) for k in a)
    else:
        off = [np.abs(a["ego"][:, [0, 1, 3]] - b["ego"][:, [0, 1, 3]]).max() for a, b in zip(kept, again)]; assert max(off) < 1e-2, off
    with pytest.raises(ValueError): streetloom.Replay(f, vehicles=3)

def test_score(): s = sc.Score(100.); [s.add(0, 1.) for _ in range(50)]; assert s.value == pytest.approx(50); s.add(1, 0); s.add(1, 0); assert s.value == pytest.approx(50 / 1.7)

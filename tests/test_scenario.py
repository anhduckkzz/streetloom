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

@pytest.mark.parametrize("s", sc.ALL + (sc.pick(),), ids=lambda s: s.__name__)
def test_every_scenario_runs_and_repeats(s):
    a, b = (streetloom.make(worlds=3, scenario=s, tyres=True, auto_reset=False, **K) for _ in range(2)); a.reset(seed=4); b.reset(seed=4)
    for _ in range(150): x, y = a.step()[0], b.step()[0]; assert all(np.array_equal(x[k], y[k]) for k in x), s
    a.close(); b.close()

@pytest.mark.parametrize("s, least", [(sc.rear_ended, 3), (sc.sideswiped, 5), (sc.t_boned, 9), (sc.pile_up, 4)], ids=lambda s: getattr(s, "__name__", None))
def test_accidents_happen(s, least):
    """The ego only follows its lane and still gets hit; in the chain accident the others hit each other."""
    n = 16 if s is sc.t_boned else 8; env = streetloom.make(worlds=n, scenario=s, tyres=True, auto_reset=False, cameras=None, device="cpu", vehicles=40, pedestrians=20); env.reset(seed=3); hit = np.zeros(n, bool)
    for t in range(600 if s is sc.t_boned else 360):   # it needs a green light, and the ego may have to wait for one
        f = env.step()[4]["flags"]
        if s is not sc.pile_up: hit |= f & streetloom.HIT_VEHICLE > 0
        elif t % 20 == 19: hit |= [sum(int(c.state) & sc.WRECK > 0 for c in env.world(w).cars()) >= 2 for w in range(n)]
    assert hit.sum() >= least, hit; env.close()

def test_people_and_cyclists_fall():
    env = streetloom.make(auto_reset=False, **K); w = env.world(); w.clear(); p = w.person(w.point(20, 5), w.point(20, 9), who="child"); assert p.type >= sc.ADULTS; p.fall(); c = w.car(ahead=30, speed=4., kind="cyclist"); run(env, 20); assert int(p.state) & sc.FALLEN and p.height < .8
    c.fall(); run(env, 60); assert c.speed == 0 and int(c.state) & sc.WRECK and sum(int(q.state) & sc.FALLEN > 0 for q in w.people()) == 2; p.walk(1.4, w.point(20, 9)); run(env, 80); assert not int(p.state) & sc.FALLEN and p.height > .8
    with pytest.raises(ValueError): w.car(ahead=60).fall()

def test_a_rider_comes_off_where_nobody_walks():
    """In the country there are no pavements and so no pedestrians, but there is a place for the rider."""
    env = streetloom.make(map="region", worlds=10, scenario="cyclist_falls", auto_reset=False, dt=1 / 24, **{**K, "vehicles": 30}); env.reset(seed=5); run(env, 170); down = [sum(int(p.state) & sc.FALLEN > 0 for p in env.world(i).people()) for i in range(10)]
    assert down[3] == 1 and all(down[i] >= any(int(c.state) & sc.WRECK for c in env.world(i).cars() if c.type >= len(sc.KINDS) - 3) for i in range(10)); env.close()

@pytest.mark.parametrize("left", (-1.1, 0., 1.1))
@pytest.mark.parametrize("along", (False, True))
def test_drivers_stop_for_who_lies_on_the_road(left, along):
    """Whichever way they lie, and also when they lie towards one side of the lane."""
    env = streetloom.make(auto_reset=False, **K); w = env.world(); w.clear(); run(env, 60); p = w.person(w.point(45, left), w.point(60, left) if along else w.point(45, left + 9), pace=1.); p.fall(); run(env, 300)
    assert p.ahead > 2.3 and w.ego.speed < .5; env.close()

@pytest.mark.parametrize("who", ("adult", "child"))
@pytest.mark.parametrize("side", (1, -1))
def test_somebody_trips(who, side):
    """They fall to the side that was asked for, lie still, and get up where they lay."""
    env = streetloom.make(auto_reset=False, **K); w = env.world(); w.clear(); p = w.person(w.point(20, 0), w.point(60, 0), pace=1.4, who=who); run(env, 10); y = p.left; p.fall(side); run(env, 60)
    assert side * (p.left - y) > .4 and p.height < .7 and max(p.length, p.width) > .7 and int(p.state) & sc.FALLEN; a = p.x, p.y; run(env, 30); assert math.hypot(p.x - a[0], p.y - a[1]) < .02
    p.walk(0., w.point(60, 0)); run(env, 60); assert not int(p.state) & sc.FALLEN and p.height > .9 and math.hypot(p.x - a[0], p.y - a[1]) < 1.6; env.close()

@pytest.mark.parametrize("kind", ("cyclist", "cyclist_woman", "cyclist_child", "motorbike", "motorbike_woman", "scooter", "scooter_woman"))
@pytest.mark.parametrize("side", (1, -1))
def test_a_rider_comes_off(kind, side):
    """The rider leaves what they ride, slides, lies beside it at rest, and can get up and walk away."""
    env = streetloom.make(auto_reset=False, **K); w = env.world(); w.clear(); c = w.car(ahead=25, speed=4.5, kind=kind); run(env, 5); c.fall(side); run(env, 60); (p,) = w.people()
    d = lambda: math.hypot(p.x - c.x, p.y - c.y); assert .7 < d() < 3.5 and p.height < .7 and max(p.length, p.width) > .8 and int(p.state) & sc.FALLEN; x, y = p.x, p.y; run(env, 40); assert math.hypot(p.x - x, p.y - y) < .02
    p.walk(1.4, w.point(40, 6)); run(env, 80); assert not int(p.state) & sc.FALLEN and p.height > .8 and p.speed > 1; env.close()
    env.close()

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


def test_two_wheels_ride_in_traffic():
    def share(**k):
        env = streetloom.make(worlds=16, cameras=None, device="cpu", auto_reset=False, **k); o = env.reset(seed=3); n = m = 0
        for _ in range(4):
            q = o["objects"]; cars = q[..., 0] == 1; n += (cars & (q[..., 6] < 1.)).sum(); m += cars.sum()
            for _ in range(150): o, *_ = env.step()
        env.close(); return n / m
    assert share(cyclists=0., motorbikes=0.) == 0 and .03 < share(motorbikes=0.) < .13 and share(cyclists=.4, motorbikes=0.) > .25 and .03 < share(cyclists=0.) < .13 and share(cyclists=0., motorbikes=.4) > .25
    with pytest.raises(ValueError): streetloom.make(cameras=None, device="cpu", cyclists=2)
    with pytest.raises(ValueError): streetloom.make(cameras=None, device="cpu", motorbikes=-1)
def test_motorbikes_keep_up_with_cars():
    """They ride at the speed of the cars around them, bicycles do not."""
    env = streetloom.make(auto_reset=False, **K); v = {}
    for kind in ("motorbike", "scooter", "cyclist"): env.reset(seed=3); w = env.world(); w.clear(); c = w.car(ahead=40, speed=5., kind=kind); top = 0; [top := max(top, (env.step(), c.speed)[1]) for _ in range(160)]; v[kind] = top
    assert v["motorbike"] > 8 and v["scooter"] > 8 and v["cyclist"] < 6.5; env.close()

def test_who_ignores_red_lights_does_not_slow_down_for_them():
    """Red lights that do not count change nothing: the same drive as with green ones, metre for metre. Otherwise the ego stops."""
    with streetloom.make(map="city", cameras=None, device="cpu", auto_reset=False, vehicles=0, pedestrians=0) as env:
        ways = {}
        for color, ignore in (("green", True), ("red", True), ("red", False)):
            env.reset(seed=1); w = env.world(); w.ego.tune(ignore_lights=ignore); v, flags = [], 0
            for _ in range(220):
                n = w.light_ahead()
                if n is not None: w.set_light(n, color)
                o, *_, i = env.step(); v.append(float(o["ego"][0][3])); flags |= int(i["flags"][0])
            ways[color, ignore] = v, bool(flags & streetloom.RED_LIGHT)
        assert ways["red", True][0] == ways["green", True][0] and ways["red", True][1] and not ways["green", True][1]
        assert not ways["red", False][1] and min(ways["red", False][0]) < 5

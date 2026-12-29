"""Finding the situations in which a driver crashes."""
import json, numpy as np, pytest
import streetloom
from streetloom import cli, plugins
from streetloom.search import Dice, Report, _danger, search

def blind(obs):      # keeps the lane, sees nobody
    r = obs["route"]; a = np.zeros((len(r), 2), np.float32); a[:, 1] = np.clip(1.6 * np.arctan2(r[:, 2, 1], r[:, 2, 0]), -1, 1); a[:, 0] = np.clip((8 - obs["ego"][:, 3]) * .6, -1, .6); return a
def test_dice():
    d = Dice([.5, .25, .99, 0., .5, .7], 1); assert d.uniform(2, 4) == 3 and d.integers(4) == 1 and d.choice(["a", "b"]) == "b" and d.random() == 0 and d.normal(3) == 3 and d.uniform() == .7
    e, f = Dice([], 7), Dice([], 7); assert e.uniform(size=3).tolist() == f.uniform(size=3).tolist() and e.gamma(2.) == f.gamma(2.) and sorted(e.permutation(5)) == list(range(5)) and len(set(e.choice(9, 4, replace=False))) == 4 and e.choice([1, 2], p=[0, 1]) == 2
def test_danger():
    o = np.zeros((4, 8, 8), np.float32); o[0, 0] = 1, 12, 0, 0, 0, 4.6, 1.9, 1; o[1, 0] = 1, 40, 0, 0, 0, 4.6, 1.9, 1; o[2, 0] = 1, 12, 8, 0, 0, 4.6, 1.9, 1; d = _danger(o, np.float32([10, 10, 10, 10])); assert d[0] > d[1] and d[0] > d[2] > -1 and d[3] == 0
def test_finds_repeats_and_explains(tmp_path):
    a = search(blind, ["child_runs_out", "sudden_stop"], tries=80, worlds=16, seed=3, seconds=8); b = search(blind, ["child_runs_out", "sudden_stop"], tries=80, worlds=16, seed=3, seconds=8); assert str(a) == str(b) and a.failures == b.failures
    assert a.tries == 80 and a.crashes >= 5 and sum(n for n, _ in a.scenarios.values()) == 80 and 0 < a.by_chance[0] < 80; assert all(f.confirmed for f in a.failures) and any(f.avoidable for f in a.failures)
    a.save(tmp_path / "r.json"); r = Report.load(tmp_path / "r.json"); assert r.failures == a.failures; f = r.failures[0]; flags = [x for _, _, x in r.replay(f, blind, cameras=None)]; dt = f.seconds / next(i for i, x in enumerate(flags) if x & 7); assert abs(dt - .05) < 1e-6      # alone and in company, the same crash at the same moment
def test_scenarios_of_mine_and_mistakes():
    @plugins.scenario("test_wall")
    def wall(world, rng): world.car(ahead=float(rng.uniform(20, 60)), speed=0.).brake(9)
    try: r = search(blind, "test_wall", tries=16, worlds=8, seconds=8, explain=False)
    finally: plugins.unregister("scenario", "test_wall")
    assert r.crashes and r.failures[0].scenario == "test_wall"
    for bad, say in ((dict(scenarios="nope"), "unknown scenario"), (dict(weather="hail"), "unknown weather"), (dict(tries=0), "positive"), (dict(events=("bang",)), "unknown")):
        with pytest.raises(ValueError, match=say): search(blind, **bad)
    with pytest.raises(TypeError, match="set by the search"): search(blind, auto_reset=True)
def test_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path); (tmp_path / "my_driver_x.py").write_text("import numpy as np\ndef drive(obs): return np.tile(np.float32([.4, 0]), (len(obs['ego']), 1))\n")
    assert cli.main("search --policy my_driver_x:drive --scenarios sudden_stop child_runs_out --tries 40 --worlds 8 --seconds 6 --keep 2 --videos 1 --out o".split()) == 0; d = json.load(open("o/report.json")); assert d["failures"] and len(list((tmp_path / "o").glob("*.mp4"))) == 1
    assert cli.main("replay o/report.json 0 again.mp4 --policy my_driver_x:drive --size 320x180".split()) == 0 and (tmp_path / "again.mp4").stat().st_size > 5000
    assert cli.main("search --policy my_driver_x:fly".split()) == 1 and "no fly" in capsys.readouterr().err

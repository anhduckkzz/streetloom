"""The simulator as functions: tools, tasks, the pilot, HTTP, the command line, and what they need from the engine."""
import json, math, os, re, subprocess, sys, urllib.error, urllib.request
import numpy as np, pytest
import streetloom
from streetloom import http_api, pilot, skills, tasks, tools

@pytest.fixture(scope="module")
def s(tmp_path_factory):
    with tools.Session(folder=str(tmp_path_factory.mktemp("files"))) as s: yield s
def city(s, seed=1, **k): return s.start(**{**dict(map="city", seed=seed, cameras="none", vehicles=20, pedestrians=10), **k})

def test_schemas():
    jsonschema = pytest.importorskip("jsonschema")
    for t in tools.TOOLS.values(): jsonschema.Draft202012Validator.check_schema(t.schema); assert len(t.about) > 20 and t.group in tools.GROUPS, t.name
    a, o = tools.schemas("anthropic"), tools.schemas("openai"); assert a[0]["input_schema"]["type"] == "object" and o[0]["function"]["name"] == a[0]["name"] and len(a) == len(o) == len(tools.TOOLS)
    assert {t["name"] for t in tools.schemas(groups="ego")} == {"go_to", "set_driver"}
    with pytest.raises(ValueError, match="style"): tools.schemas("x")
def test_mistakes_say_what_to_do():
    s = tools.Session()
    for call, text in ((("drive",), "call start first"), (("driv",), "did you mean 'drive'"), (("drive", {"second": 1}), "did you mean 'seconds'"), (("drive", {"seconds": "1"}), "must be a number"), (("place", {"ahead": 3}), "needs 'kind'"), (("start", {"cameras": "fron"}), "did you mean 'front'"), (("drive", {"seconds": float("nan")}), "number"), (("start", {"seed": 1.5}), "whole number"), (("start", {"seed": True}), "whole number")):
        with pytest.raises(ValueError, match=re.escape(text)): s.call(*call)
def test_own_tool(s):
    try:
        @tools.tool("world", reads=True, n="a number")
        def twice(s, n: int) -> dict:
            """Gives the double of a number, for this test."""
            return dict(n=2 * n)
        assert s.call("twice", {"n": 4}) == {"n": 8} == s.twice(4) and "twice" in {t["name"] for t in tools.schemas()}
    finally: tools.TOOLS.pop("twice")

def test_same_calls_same_result(s):
    city(s); s.batch([{"tool": "place", "arguments": {"kind": "bus", "ahead": 30, "name": "bus"}}, {"tool": "drive", "arguments": {"seconds": 2}}]); s.drive(3, speed=6, steering=.02); s.set_driver(style="aggressive"); s.stage("cut_in", seed=3); s.drive(4); now, log = s.describe(40), s.events(); calls = s.history()["calls"]
    assert [c["tool"] for c in calls] == ["start", "place", "drive", "drive", "set_driver", "stage", "drive"]
    with tools.Session() as o: r = o.batch(json.loads(json.dumps(calls))); assert r["done"] == len(calls) and o.describe(40) == now and o.events() == log
    city(s, seed=9); s.wear_road_paint(.5); s.batch(calls); assert s.describe(40) == now and s.env.worn() == 0      # the simulator that is there is used again
def test_go_back_takes_everything_back(s):
    city(s); s.place("truck", 25, name="truck"); s.go_to(ahead=100); s.remember("a"); before = s.describe(), s.status(), s.events(); s.set_light("red") if s.road()["traffic_light"] else None; s.command("truck", "remove"); s.drive(5); assert "truck" not in s.status()["names"]; s.go_back("a"); assert (s.describe(), s.status(), s.events()) == before

def test_who_was_hit(s):
    city(s, vehicles=0, pedestrians=0); s.place("truck", 40, name="wall"); s.command("wall", "brake"); s.set_driver(ignore_vehicles=True, change_lanes=False); r = s.drive(20, until=["crash"]); e = r["events"][-1]; assert r["stopped_because"] == "crash" and e["event"] == "hit_vehicle" and e["name"] == "wall" and e["side"] == "front" and e["impact_speed"] > 3, r
    assert s.events(kind="hit_vehicle")["found"] == 1 and s.find_actors(who="wall")["actors"][0]["id"] == e["id"]
def test_empty_world_stays_empty_and_has_room(s):
    assert not city(s, vehicles=0, pedestrians=0)["nearby"]; r = s.drive(10); assert not r["nearby"]; n = [s.place("sedan", 20 + 9 * i)["id"] for i in range(5)] + [s.place("child", 15, 6 + i)["id"] for i in range(5)]; assert len(set(n)) == 10 == s.find_actors(within=200)["found"]; assert len(city(s, vehicles=3, pedestrians=2)["nearby"]) == 5
def test_driver_obeys(s):
    city(s, vehicles=0, pedestrians=0); s.set_driver(max_speed=4); assert s.drive(8)["car"]["speed"] < 4.3; s.command("ego", "brake"); assert s.drive(10, until=["stopped"])["stopped_because"] == "stopped"; s.set_driver(style="normal"); assert s.drive(5, until=["moving"])["stopped_because"] == "moving"
    s.drive(4, speed=0.); x = s.drive(6, speed=2, reverse=True); assert x["drove_metres"] < -3 and x["car"]["speed"] < -1; assert s.drive(6)["car"]["speed"] > 1      # stops and changes gear by itself
def test_lights(s):
    for seed in range(8):
        city(s, seed=seed, vehicles=20, pedestrians=0); r = s.road()
        if r["traffic_light"] and r["junction"]["stop_line_ahead"] > 40: break
    k = s.set_light("red")["light"]; r = s.drive(120, until=["stopped", "red_light"]); assert r["stopped_because"] == "stopped" and r["car"]["traffic_light"] == "red" and not s.events(kind="red_light")["found"]; w = s.world
    assert s.drive(40)["drove_metres"] < 9 and w.lights_set == 1      # the clock would have turned it green by now
    s.set_light("green"); m = s.env.map; j = m.lights[k]["junction"]; other = [n for n, l in m.lights.items() if l["junction"] == j and l["phase"] != m.lights[k]["phase"]]; assert {w.light(n) for n in other} <= {"red"} and s.drive(8)["drove_metres"] > 15
    s.set_light("auto", k); assert w.light(k) == m.color(k, w.time)
    at = s.env.save(); s.set_light("red", k); n = w.lights_set; s.env.restore(at); assert w.lights_set < n
def test_lights_in_recordings_and_forecasts(tmp_path):
    from streetloom import motion
    with streetloom.make(map="city", cameras=None, device="cpu", vehicles=4, pedestrians=0, auto_reset=False) as env:
        env.record(str(tmp_path / "r.slr")); w = env.world(); k = next(iter(env.map.lights)); w.set_light(k, "yellow"); d = motion.Drive(env, 0, 0)
        for _ in range(30): env.step(); d._note(w)
        d._close()
        assert d.color(k, 3) == "yellow" == d.cut(.5, 1.).color(k, 1); end = w.actors.copy(); env.stop_recording()
    r = streetloom.Replay(str(tmp_path / "r.slr")); [None for _ in r]; w = r.env.world(); w._stale = True; assert w.light(k) == "yellow" and np.array_equal(w.actors, end)

def test_pilot_follows_a_path(s):
    city(s, vehicles=0, pedestrians=0); r = s.follow_path([[10, 0], [25, .8], [40, .8], [60, 0]], speed=8, stop=True); assert r["reached_end"] and r["metres_from_end"] < 1.6 and r["largest_distance_from_path"] < .5 and abs(r["car"]["speed"]) < .2, r
    e = np.zeros((2, 15), np.float32); e[:, 3] = 8; p = np.stack([np.linspace(2, 20, 10), np.linspace(0, 6, 10)], 1); a = pilot.track(np.stack([p, p * (1, -1)]), e, speed=8); assert a.shape == (2, 2) and a[0, 1] > .1 and a[0, 1] == pytest.approx(-a[1, 1])
    fast = np.stack([np.arange(1, 7) * 6., np.zeros(6)], 1); assert pilot.track(fast, e, dt=.5)[0, 0] > .5 and pilot.track(fast / 4, e, dt=.5)[0, 0] < -.5 and pilot.track([[3., 0.]], e[:1], speed=8, stop=True)[0, 0] < 0
    e[:, 3] = .5; stand = np.tile([[-.1, 0.]], (20, 1)); assert (pilot.track(stand, e, dt=.1)[:, 0] < 0).all() and (pilot.track(stand * 30, e, dt=.1) <= 0).all()      # past the place to stop at: brake, do not hurry on
    e[:, 3] = 8; late = np.stack([np.arange(-4, 40) * .8, np.zeros(44)], 1); assert abs(pilot.track(late, e, dt=.1)[0, 0]) < 1.01 and pilot.track(late, e, dt=.1)[0, 0] < pilot.track(late[5:], e, dt=.1)[0, 0]      # ahead of its time: slower
    with pytest.raises(ValueError): pilot.track(p, e)
def test_tasks(tmp_path):
    def lane(s): s.command("ego", "lane_left"); s.drive(20)
    def quits(s): s.drive(1)
    def brakes(obs): return [[-1., 0.]]
    kw = dict(vehicles=10, pedestrians=5, cameras=None); r = tasks.evaluate(tasks=["turn_left", "turn_right", "red_light", "reach_destination"], seeds=2, **kw); assert r.achieved == 1 and r.score == 100, str(r)
    assert tasks.evaluate(agent=lane, tasks="change_lane", seeds=2, **kw).achieved == 1; r = tasks.evaluate(agent=quits, tasks="change_lane", seeds=1, **kw); assert r.score == 0 and r.rows[0]["reason"] == "gave up"
    r = tasks.evaluate(brakes, tasks="cut_in", seeds=1, **kw); assert r.rows[0]["reason"] == "hardly moved"; r.save(str(tmp_path / "r.json")); assert json.load(open(tmp_path / "r.json"))["rows"][0]["name"] == "cut_in"
    with pytest.raises(TypeError): streetloom.plugins.register("task", "x", 3)
def test_session_in_a_simulator_of_mine():
    with streetloom.make(worlds=2, map="region", cameras=None, device="cpu", vehicles=5, pedestrians=0, auto_reset=False) as env:
        env.reset(seed=1); s = tools.Session(env); s.place("taxi", 20, name="t"); env.step(); assert s.drive(1)["drove_seconds"] == 1 and env.steps[0] == 21 and s.find_actors(who="t")["found"]
        for n in ("start", "stop", "make_dataset"):
            with pytest.raises(ValueError, match="program"): s.call(n, {"name": "x"} if n == "make_dataset" else {})
        s.close(); env.step()
def test_the_route_is_known_before_time_passes(s):
    """What a policy sees first after `start_task` and `go_to` leads to the goal, not where the car would have gone."""
    def bend(): d = np.diff(np.concatenate([[[0, 0]], s.obs["route"][0]]), axis=0); d = d[np.hypot(*d.T) > .05]; a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); return np.degrees(a[-1] - a[0])
    for seed in (0, 2, 4): s.start_task("turn_left", seed=seed, cameras="none"); assert bend() > 60; s.start_task("turn_right", seed=seed, cameras="none"); assert bend() < -60
    s.go_to(ahead=20.); a = np.array(s.obs["route"][0]); s.refresh(); assert np.allclose(a, s.obs["route"][0], atol=1e-3)
def test_look_from_outside(s):
    s.start(map="region", seed=5, width=320, height=180, vehicles=5, pedestrians=0); a = s.look(); b = s.look(view="behind"); assert a.array.shape == (180, 320, 3) and np.array_equal(a.array, s.look().array) and abs(a.array.astype(int) - b.array).mean() > 3 and a.jpeg()[:2] == b"\xff\xd8"
    with pytest.raises(ValueError, match="inside"): s.history(save_as="../x")

def ask(url, data=None, method=None, **head):
    q = urllib.request.Request(url, data, {k.replace("_", "-"): v for k, v in head.items()}, method=method)
    try:
        with urllib.request.urlopen(q, timeout=60) as r: return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e: return e.code, e.headers, e.read()
def test_http(s):
    J = dict(Content_Type="application/json")
    with http_api.Server(port=0, session=s, most=2) as h:
        d = json.loads(ask(h.url + "/openapi.json")[2]); assert d["openapi"] == "3.1.0" and set(tools.TOOLS) == {p.split("/")[-1] for p in d["paths"] if "/tools/" in p}; assert len(json.loads(ask(h.url + "/v1/tools?style=openai")[2])) == len(tools.TOOLS)
        c = http_api.Client(h.url); c.start(map="region", seed=5, width=320, height=180, vehicles=5, pedestrians=0); assert c.drive(seconds=1)["drove_seconds"] == 1 and s.world.seconds == 1; assert ask(h.url + "/v1/tools/look", b"{}", Accept="image/jpeg", **J)[2][:2] == b"\xff\xd8" and c.look()["type"] == "image"
        with pytest.raises(ValueError, match="did you mean"): c.drive(second=1)
        with pytest.raises(urllib.error.HTTPError, match="405"): urllib.request.urlopen(urllib.request.Request(h.url + "/v1/tools/status", method="PUT"))
        for path, body, code in (("status", b"x" * 300_000, 415), ("nothing", b"x" * 300_000, 404), ("status", b"x" * (http_api.BODY + 1), 413)): assert [ask(h.url + "/v1/tools/" + path, body)[0] for _ in range(5)] == [code] * 5       # refused, with all of it on the way
        other = http_api.Client(h.url, session="b"); assert other.status() == {"running": False} and json.loads(ask(h.url + "/v1/sessions")[2]) == ["", "b"]
        with pytest.raises(ValueError, match="sessions are open"): http_api.Client(h.url, session="c").status()
        assert ask(h.url + "/v1/sessions/b", method="DELETE")[0] == 200 and ask(h.url + "/v1/sessions/b", method="DELETE")[0] == 404; u = h.url + "/v1/tools/status"
        assert [ask(u, b"{}", **k)[0] for k in (J, dict(Content_Type="text/plain"), dict(J, Origin="https://example.com"), dict(J, Host="example.com"))] == [200, 415, 403, 403] and ask(u, b"{", **J)[0] == 400 and ask(h.url + "/v1/tools/nope", b"{}", **J)[0] == 404
    with http_api.Server(port=0, token="secret", groups=["world"]) as h:
        assert ask(h.url + "/v1/tools")[0] == 401; c = http_api.Client(h.url, "secret"); assert c.status() == {"running": False}
        with pytest.raises(ValueError, match="no tool"): c.drive()
        with pytest.raises(ValueError, match="not offered"): c.batch(calls=[{"tool": "drive"}])
    with pytest.raises(ValueError, match="token"): http_api.Server(host="0.0.0.0", port=0)

def test_command_line(s, tmp_path):
    env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(streetloom.__file__)), "PYTHONIOENCODING": "utf8"}; run = lambda *a: subprocess.run([sys.executable, "-m", "streetloom", *a], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=100)
    assert json.loads(run("tools", "--format", "openai").stdout)[0]["type"] == "function" and "follow_path" in run("tools").stdout and "did you mean" in run("tools", "driv").stderr
    assert len(run("skills", "install", "k").stdout.split()) == len(skills.names()) and "all there" in run("skills", "install", "k").stdout
    with http_api.Server(port=0, session=s) as h: city(s); assert json.loads(run("call", "drive", "seconds=1", "--url", h.url).stdout)["drove_seconds"] == 1
    r = run("call", "--file", s.history(save_as="h")["file"]); assert r.returncode == 0 and '"drove_seconds": 1' in r.stdout, r.stderr
def test_lanes_by_any_way():
    """To the next lane with a destination, a path or an order, as language models did it. However it got there, the car knows its lane."""
    from streetloom import tools
    with tools.Session() as s:
        ways = dict(lane=lambda l: s.go_to(lane=l), place=lambda l: s.go_to(ahead=40, left=3.5), order=lambda l: s.command("ego", "lane_left"), path=lambda l: s.follow_path([[12, 2], [24, 3.5], [70, 3.5]]))
        for name, way in ways.items():
            s.start_task("change_lane", seed=0); to = s.road()["left"]["lane"]; r = way(to)
            if "left" in r: assert 30 < r["ahead"] < 50, (name, r)
            s.call("drive", {"seconds": 10, "until": "arrived"}); assert s.task_status()["state"] == "achieved", name; c = s.describe()["car"]; assert c["lane"] == to and abs(c["off_lane_centre"]) < .6, name; assert [e["side"] for e in s.events()["events"] if e["event"] == "changed_lane"] == ["left"], name

def test_skills_name_real_tools():
    for n in skills.names():
        t = skills.read(n); assert t.startswith(f"---\nname: {n}\ndescription: ") and len(skills.about(n)) < 1024
        for c in re.findall(r"`(\w+)\(", t): assert c in tools.TOOLS or c in ("policy", "agent", "help", "make"), (n, c)
        for b in re.findall(r"```json\n(.*?)```", t, re.S): [tools.TOOLS[c["tool"]].check(c["arguments"]) for c in json.loads(b)["calls"]]

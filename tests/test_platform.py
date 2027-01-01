"""Plugins, configuration files, downloads, the command line, the server and MCP. Without cameras, nothing here touches the GPU."""
import asyncio, http.server, json, os, socket, sys, threading
import numpy as np, pytest
import streetloom
from streetloom import assets, cli, config, plugins, remote

K = dict(cameras=None, vehicles=12, pedestrians=8)

# ---- plugins
def test_names_work_in_make():
    a = streetloom.make(device="cpu", scenario="pile_up", reward="comfort", sensors=["imu", "bev"], map="region", **K); o = a.reset(seed=1); assert o["imu"].shape == (1, 3) and o["bev"].shape == (1, 256, 256, 3) and o["bev"].any(); a.step(); a.close()
    b = streetloom.make(device="cpu", scenario=["cut_in", streetloom.scenario.hard_brake], sensors={"twice": lambda env, obs: obs["ego"] * 2}, **K); o = b.reset(seed=1); assert (o["twice"] == o["ego"] * 2).all(); b.close()
@pytest.mark.parametrize("bad, say", [(dict(scenario="cut_on"), "cut_in"), (dict(reward="nice"), "comfort"), (dict(sensors=["bevv"]), "bev"), (dict(sensors={"ego": abs}), "already exists"), (dict(map="regoin"), "region"), (dict(map="none.xodr"), "no map")])
def test_wrong_names_say_what_is_right(bad, say):
    with pytest.raises((ValueError, FileNotFoundError), match=say): streetloom.make(device="cpu", **{**K, **bad})
def test_own_plugins(monkeypatch, tmp_path):
    called = []
    @plugins.scenario
    def my_story(world, rng): called.append(world.index)
    plugins.register("reward", "ones", lambda ego, flags: np.ones(len(ego)))
    try:
        with streetloom.make(device="cpu", worlds=2, scenario="my_story", reward="ones", **K) as e: assert set(called) == {0, 1} and (e.step()[1] == 1).all()
        with pytest.raises(ValueError, match="already"): plugins.register("scenario", "cut_in", my_story)
        with pytest.raises(TypeError): plugins.register("reward", "x", 3)
        assert "my_story" in plugins.names("scenario") and "my_story" in plugins.catalog()["scenario"]
    finally: plugins.unregister("scenario", "my_story"); plugins.unregister("reward", "ones")
    (tmp_path / "street_plug.py").write_text("from streetloom import plugins\nplugins.register('rig', 'one_eye', dict(cameras=[dict(yaw=5)], lidar=None), replace=True)\n"); monkeypatch.syspath_prepend(tmp_path); plugins.load("street_plug"); assert plugins.get("rig", "one_eye")["cameras"][0]["yaw"] == 5; plugins.unregister("rig", "one_eye")
def test_a_broken_installed_plugin_only_warns(monkeypatch):
    monkeypatch.setattr(plugins, "_loaded", False); monkeypatch.setenv("STREETLOOM_PLUGINS", "no_such_module_here")
    with pytest.warns(UserWarning, match="no_such_module_here"): plugins.names("reward")
    assert "no_such_module_here" in plugins.failed; plugins.failed.clear()

# ---- configuration
def test_the_example_is_valid(tmp_path):
    p = tmp_path / "run.toml"; assert cli.main(["init", str(p)]) == 0 and cli.main(["init", str(p)]) == 1; c = config.load(p, {"env.worlds": 3, "run.seed": 9}); assert c.env["map"] == "region" and c.env["worlds"] == 3 and c.run["seed"] == 9 and c.dataset["folder"] == "out"
def test_files_and_runs(tmp_path):
    d = dict(env=dict(K, device="cpu", worlds=2, scenario="cut_in"), run=dict(seed=3, steps=40)); out = []
    for n, f in (("a.json", json.dumps(d)), ("a.yaml", json.dumps(d))): (tmp_path / n).write_text(f); out.append(config.run(config.load(tmp_path / n), say=None))
    assert out[0] == out[1] and out[0]["steps"] == 80 and out[0]["metres"] > 1; assert config.load(config.load(d).to_dict()).to_dict() == config.load(d).to_dict()
@pytest.mark.parametrize("bad, say", [(dict(envv={}), "env"), (dict(env=dict(wether="rain")), "weather"), (dict(run=dict(sed=1)), "seed"), (dict(dataset={}), "folder"), (dict(env=3), "table")])
def test_mistakes_in_a_configuration(bad, say):
    with pytest.raises(ValueError, match=say): config.load(bad)

# ---- downloads
def test_fetch_goes_on_and_checks(tmp_path):
    data = np.random.default_rng(0).bytes(3_000_000); import hashlib; sha = hashlib.sha256(data).hexdigest(); asked = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            r = self.headers.get("Range"); a = int(r[6:-1]) if r else 0; asked.append(a); self.send_response(206 if r else 200); self.send_header("Content-Length", str(len(data) - a)); self.end_headers(); self.wfile.write(data[a:])
        def log_message(self, *a): pass
    s = http.server.HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{s.server_port}/x"; f = str(tmp_path / "d" / "x")
    os.makedirs(tmp_path / "d"); open(f + ".part", "wb").write(data[:1_000_000]); assert assets.fetch(url, f, len(data), sha, quiet=True) == f and open(f, "rb").read() == data and asked == [1_000_000]
    assets.fetch(url, f, len(data), sha, quiet=True); assert len(asked) == 1
    with pytest.raises(OSError, match="damaged"): assets.fetch(url, str(tmp_path / "y"), len(data), "0" * 64, quiet=True)
    assert not (tmp_path / "y").exists() and not (tmp_path / "y.part").exists(); s.shutdown()
def test_no_city(monkeypatch, tmp_path):
    monkeypatch.setattr(assets, "pack", lambda: None)
    with pytest.raises(FileNotFoundError, match="streetloom download city"): streetloom.make(device="cpu", **K)

# ---- the server
@pytest.fixture(scope="module")
def server():
    with remote.Server(port=0, token="secret", most=2) as s: yield s
def test_the_same_drive_from_afar(server):
    k = dict(K, worlds=2, scenario="cut_in", map="region"); a = streetloom.make(device="cpu", **k)
    with streetloom.connect(f"127.0.0.1:{server.port}", token="secret", **k) as b:
        assert {"lidars", "radars", "width", "height"} <= set(vars(b)) and (b.width, len(b.lidars)) == (k.get("width", 1280), 0 if not k.get("lidar") else len(b.lidars) or 1)
        x, y = a.reset(seed=5), b.reset(seed=5); act = np.array([[.4, .05], [.2, 0.]], np.float32)
        for i in range(60):
            assert all(np.array_equal(x[n], y[n]) for n in x) and set(x) == set(y); (x, *p), (y, *q) = a.step(act if i % 2 else None), b.step(act if i % 2 else None)
            assert all(np.array_equal(u, v) for u, v in zip(p[:3], q[:3])) and (p[3]["flags"] == q[3]["flags"]).all()
        b.set_paint(.5, 1); assert b.worn(1) == .5 and b.worn(0) == 0 and b.map.raw == a.map.raw
        c, d = a.world(1).car(ahead=25, speed=5), b.world(1).car(ahead=25, speed=5); assert c.x == d.x and c.number == d.number; fired = []; b.world(1).when(lambda w: d.ahead > 0, lambda: fired.append(1)); b.step(only=("ego",)); assert fired
        l, m = a.lanes(1, 50), b.lanes(1, 50); assert len(l) == len(m)
        a.step(); l, m = a.lanes(1, 50), b.lanes(1, 50); assert [i["kind"] for i in l] == [i["kind"] for i in m] and np.array_equal(l[0]["points"], m[0]["points"]); assert set(b.reset(seed=1, only=["ego"])) == {"ego"}
    a.close()
def test_a_camera_leaves_the_car_from_afar(server):
    k = dict(K, cameras=[dict(x=1.4)], width=320, height=180, outputs=("rgb", "depth")); a = streetloom.make(device="cpu", **k)
    with streetloom.connect(f"127.0.0.1:{server.port}", token="secret", **k) as b:
        home = np.array(a.reset(seed=5)["depth"]); b.reset(seed=5); e = a.world(0).ego; [v.fly_to((e.x, e.y, e.z + 40), pitch=-70) for v in (a, b)]; x, y = a.look(), b.look()
        assert all(np.array_equal(x[n], y[n]) for n in x) and not np.array_equal(x["depth"], home); [v.fly_to() for v in (a, b)]; assert np.array_equal(b.look()["depth"], home)
    a.close()
def test_who_may_not_come_in(server):
    at = f"127.0.0.1:{server.port}"
    with pytest.raises(RuntimeError, match="wrong token"): streetloom.connect(at, token="x", **K)
    with pytest.raises(ValueError, match="token"): remote.Server(host="0.0.0.0", port=0)
    for bad, say in ((dict(pack="C:/secret"), "unknown setting"), (dict(map="C:/Windows/win.xodr"), "unknown map"), (dict(neural="C:/x.pth"), "unknown network"), (dict(weather="snow"), "weather")):
        with pytest.raises(RuntimeError, match=say): streetloom.connect(at, token="secret", **{**K, **bad})
    with pytest.raises(TypeError, match="plugin"): streetloom.connect(at, token="secret", scenario=lambda w, r: None, **K)
    s = socket.create_connection(("127.0.0.1", server.port)); s.sendall(b"GET / HTTP/1.1\r\n\r\n"); s.settimeout(10)
    try: assert s.recv(100) == b""          # closed without an answer
    except ConnectionResetError: pass
    s.close()
def test_a_map_of_mine_is_sent_along(server):
    with streetloom.connect(f"127.0.0.1:{server.port}", token="secret", **{**K, "map": assets.maps()["hills"]}) as b: assert np.isfinite(b.reset(seed=1)["ego"]).all()

# ---- the command line
def test_commands(capsys, monkeypatch, tmp_path):
    assert cli.main(["names", "map"]) == 0 and "region" in capsys.readouterr().out; assert cli.main(["names", "--json"]) == 0 and "pile_up" in json.loads(capsys.readouterr().out)["scenario"]
    assert cli.main(["download", "moon"]) == 1 and "choose from city" in capsys.readouterr().err; assert cli.main(["run", str(tmp_path / "no.toml")]) == 1
    from streetloom import neural; monkeypatch.setattr(neural, "download", lambda n: "file of " + n); assert cli.main(["download", "natural"]) == 0 and "file of natural" in capsys.readouterr().out
def test_pictures_and_datasets_from_the_command_line(tmp_path):
    for i, o in enumerate(("rgb", "depth", "semantic", "edges")): f = tmp_path / f"{i}.png"; assert cli.main(["render", str(f), "--size", "320x180", "--output", o, "--after", ".2"]) == 0 and f.stat().st_size > 1000
    p = tmp_path / "c.json"; p.write_text(json.dumps(dict(env=dict(cameras="front", width=320, height=180), dataset=dict(folder=str(tmp_path / "d"), frames=2, every=2)))); assert cli.main(["run", str(p), "--set", "env.weather=rain"]) == 0
    r = streetloom.dataset.Frames(str(tmp_path / "d")).rows; assert len(r) == 2 and r[0]["weather"] == "rain"

# ---- MCP, through a real client
def test_mcp(tmp_path):
    pytest.importorskip("mcp"); from mcp import ClientSession, StdioServerParameters; from mcp.client.stdio import stdio_client
    env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(streetloom.__file__)), "STREETLOOM_DATA": str(tmp_path)}
    async def go():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "streetloom", "mcp"], env=env)) as (r, w), ClientSession(r, w) as c:
            await c.initialize(); have = {t.name: t for t in (await c.list_tools()).tools}; assert set(have) == set(streetloom.tools.TOOLS); assert all(t.description for t in have.values()) and have["start_task"].inputSchema["properties"]["cameras"]["enum"] == ["front", "surround", "none"]
            async def call(tool, /, **k): v = await c.call_tool(tool, k); return v, (v.content[0].text if v.content and v.content[0].type == "text" else None)
            r = await c.read_resource("streetloom://guide"); assert "follow_path" in r.contents[0].text; r = await c.get_prompt("drive_yourself", {"task": "turn_left"}); assert "turn_left" in r.messages[0].content.text
            v, t = await call("drive", secs=2); assert "did you mean 'seconds'" in t, t
            v, t = await call("drive"); assert getattr(v, "isError", getattr(v, "is_error", False)) and "call start first" in t
            v, t = await call("start", map="region", seed=2, width=320, height=180, vehicles=10, pedestrians=5); assert json.loads(t)["car"]["speed"] >= 0, t
            v, t = await call("place", kind="child", ahead=20, left=3, name="kid"); assert abs(json.loads(t)["ahead"] - 20) < 1.5; v, t = await call("command", who="kid", action="walk", value=2, ahead=20, left=-3); assert json.loads(t)["done"] == "walk"
            v, t = await call("drive", seconds=1); assert json.loads(t)["drove_seconds"] == 1.0 and any(x.get("name") == "kid" and x["left"] < 2.5 for x in json.loads(t)["nearby"]), t
            v, t = await call("remember", name="here"); assert json.loads(t)["all"] == ["here"]; v, before = await call("describe"); v, t = await call("what_if", options={"brake": [-1, 0], "as usual": None}, seconds=1); assert "brake" in t and "as usual" in t; v, t = await call("describe"); assert t == before
            await call("drive", seconds=1); v, t = await call("go_back", name="here"); assert t == before; v, t = await call("go_back", name="there"); assert "no moment" in t
            v, t = await call("batch", calls=[{"tool": "place", "arguments": {"kind": "bus", "ahead": 30}}, {"tool": "look"}]); assert json.loads(t)["done"] == 2 and v.content[1].type == "image"
            for kind in ("rgb", "semantic", "map"): v, _ = await call("look", kind=kind); assert v.content[0].type == "image" and len(v.content[0].data) > 2000
            v, t = await call("make_dataset", name="d", frames=3); assert json.loads(t)["frames"] == 3; v, t = await call("find_frames", name="d", classes=["car"]); assert "found" in t
            v, t = await call("check_labels", name="d", labels="d"); assert json.loads(t)["classes"]["all"]["recall"] == 1 and not json.loads(t)["mistakes"], t
            v, t = await call("make_dataset", name="h", frames=1, case="worn_lines"); assert json.loads(t)["frames"] == 1, t
            await call("start", map="hills", width=320, height=180, vehicles=2, pedestrians=1); assert (await call("wear_road_paint", worn=.8))[1] == "done"; v, t = await call("export_map", name="m", format="opendrive"); assert os.path.getsize(t) > 1e5
            v, t = await call("find_frames", name="../../x"); assert "inside" in t
    asyncio.run(go())

def test_lawful_reward_does_not_pay_for_speed():
    """Above the limit each metre more costs as much as it brings; below it the reward is the default one."""
    import numpy as np; from streetloom import plugins
    e = np.zeros((3, 15), np.float32); e[:, 8] = 10; e[:, 3] = 5, 10, 20; e[:, 11] = e[:, 3] * .05; r = plugins.get("reward", "lawful")(e, np.zeros(3, int)); assert np.allclose(r, [.25, .5, 0]); assert np.allclose(plugins.get("reward", "lawful")(e, np.array([1, 16, 0])), [-19.75, -4.5, 0])

"""The command `streetloom`, also `python -m streetloom`."""
import argparse, os, sys

def _size(t):
    try: w, h = map(int, t.lower().split("x")); return w, h
    except ValueError: raise argparse.ArgumentTypeError("a size is written as 1280x720") from None
def _pairs(rows):
    from .config import value
    out = {}
    for r in rows or ():
        k, eq, v = r.partition("=")
        if not eq: raise ValueError(f"--set {r}: write it as part.name=value")
        out[k.strip()] = value(v.strip())
    return out
def doctor(a):
    """Looks at everything that streetloom needs and says what is missing."""
    import platform, time
    from . import __version__, assets, plugins
    bad = []
    def line(ok, what, text): print(f"  {'ok  ' if ok else 'note' if ok is None else 'MISS'}  {what:<16} {text}"); return ok
    print(f"streetloom {__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}")
    try: line(True, "library", assets.library())
    except FileNotFoundError as e: line(False, "library", str(e)); bad.append("library")
    p = assets.pack(); line(bool(p), "city data", p or "not there; run: streetloom download city"); bad += [] if p else ["city data"]
    if not bad:
        import streetloom
        try:
            t = time.time()
            with streetloom.make(cameras="front", width=320, height=180, device="cpu", vehicles=8, pedestrians=8) as env: o = env.reset(seed=0); good = o["rgb"].std() > 5; line(good, "rendering", f"{env.gpu}, first picture after {time.time() - t:.1f} s, {env.stats()['vram_mib']:.0f} MiB of video memory"); bad += [] if good else ["rendering"]
        except Exception as e: line(False, "rendering", str(e)); bad.append("rendering")
        else:
            try: streetloom.make(cameras=None, voxels=dict(x=(0, 4), y=(0, 4), z=(0, 4), size=1), device="cpu", vehicles=1, pedestrians=1).close(); line(True, "ray tracing", "voxels, LiDAR")
            except Exception as e: line(None, "ray tracing", f"no voxels: {e}")
            try: import torch
            except ImportError: line(None, "PyTorch", 'not installed: device="cuda" and neural rendering are off')
            else:
                try: streetloom.make(cameras="front", width=64, height=64, device="cuda", vehicles=1, pedestrians=1).close(); line(True, "PyTorch", f"{torch.__version__}, pictures stay on the GPU")
                except Exception as e: line(None, "PyTorch", f'{torch.__version__}, but device="cuda" does not work: {e}')
    n = {k: len(plugins.names(k)) for k in plugins.KINDS}; line(not plugins.failed, "names", ", ".join(f"{v} {k}s" for k, v in n.items()))
    for k, e in plugins.failed.items(): line(None, "plugin", f"{k} could not be loaded: {e}")
    print("everything works" if not bad else f"missing: {', '.join(bad)}"); return 1 if bad else 0
def download(a):
    from . import assets, neural
    for n in a.what:
        if n == "city": print(assets.download_city())
        elif n in neural.WEIGHTS: print(neural.download(n))
        else: raise ValueError(f"there is no {n!r} to download; choose from city, {', '.join(neural.WEIGHTS)}")
def names(a):
    import json
    from .plugins import catalog
    c = catalog()
    if a.kind and a.kind not in c: raise ValueError(f"unknown kind {a.kind!r}; choose from {', '.join(c)}")
    c = {a.kind: c[a.kind]} if a.kind else c
    if a.json: print(json.dumps(c, indent=1))
    else: [print(f"{k}: {', '.join(v)}") for k, v in c.items()]
def init(a):
    from .config import EXAMPLE
    if os.path.exists(a.file): raise FileExistsError(f"{a.file} is already there")
    if not a.file.endswith(".toml"): raise ValueError("the example is a .toml file")
    with open(a.file, "w", encoding="utf8") as f: f.write(EXAMPLE)
    print(f"{a.file} written; start it with: streetloom run {a.file}")
def run(a):
    from . import config
    sys.path.insert(0, os.getcwd()); r = config.run(config.load(a.file, _pairs(a.set))); print(f"{r['steps']} steps, {r['metres'] / 1000:.2f} km, {r['crashes']} crashes, {r['red_lights']} red lights run")
def render(a):
    from . import make
    from .dataset import _save, _Video
    import numpy as np
    k = dict(rig=a.rig) if a.rig else dict(cameras=a.cameras, width=a.size[0], height=a.size[1]); kind = a.output; video = a.out.lower().endswith(".mp4"); need = {"edges": "rgb", "neural": "rgb"}.get(kind, kind)
    if a.neural: k["neural"] = a.neural; kind = "neural"; need = "rgb"
    with make(device="cpu", outputs=(need,), map=a.map, weather=a.weather, scenario=a.scenario, vehicles=a.vehicles, pedestrians=a.pedestrians, auto_reset=False, **k) as env:
        env.reset(seed=a.seed); lead = int(a.after / env.dt)
        for _ in range(lead): env.step(images=False)
        n = int(a.seconds / env.dt) if video else 1; film = None
        for _ in range(n):
            o = env.step()[0]; p = o[kind if kind != "edges" else "rgb"]; p = p[0][0] if isinstance(p, list) else p[0] if video or a.cameras == "front" and not a.rig else np.concatenate(list(p[0]), 1); p = p[0] if p.ndim > (2 if kind in ("depth", "semantic", "instance") else 3) else p; p = paint(kind, p)
            if not video: _save(a.out, np.ascontiguousarray(p), 95); break
            film = film or _Video(a.out, p.shape[1], p.shape[0], round(1 / env.dt)); film.add(p)
        if film: film.close()
    print(a.out)
COLORS = {1: (110, 90, 125), 2: (225, 60, 215), 3: (95, 95, 105), 4: (110, 110, 160), 5: (190, 160, 160), 6: (165, 165, 165), 7: (250, 175, 40), 8: (225, 220, 20), 9: (110, 145, 45), 10: (150, 230, 145), 11: (80, 140, 190), 12: (220, 30, 65), 13: (255, 90, 0), 14: (30, 60, 190), 15: (10, 80, 120), 16: (10, 130, 150), 18: (0, 0, 230), 19: (120, 15, 35), 20: (150, 120, 90), 21: (80, 40, 160), 23: (45, 100, 170), 24: (240, 240, 240), 26: (150, 100, 100), 28: (185, 170, 185)}
def paint(kind, a):
    """A picture to look at from any image output: colours for classes and objects, near bright and far dark for depth."""
    import numpy as np
    if kind in ("rgb", "neural"): return a
    if kind == "edges": from .control import edges; e = edges(a); return np.repeat(e[..., None], 3, 2)
    if kind == "depth": v = np.where(a > 0, 1 - np.log1p(np.clip(a, 0, 200)) / np.log(201), 0); return np.stack([255 * v ** g for g in (.8, 1.1, 1.6)], -1).astype(np.uint8)
    if kind == "semantic": t = np.zeros((256, 3), np.uint8); t[list(COLORS)] = list(COLORS.values()); return t[a]
    if kind == "instance": i = a.astype(np.uint32); return np.where(a[..., None] > 0, np.stack([(i * m >> 8) % 200 + 55 for m in (40503, 25717, 60493)], -1), 0).astype(np.uint8)
    if kind == "normal": return (a.astype(np.int16) + 128).clip(0, 255).astype(np.uint8)
    raise ValueError(f"{kind} cannot be shown as a picture; choose from rgb, depth, semantic, instance, normal, edges")
def _policy(name):
    """module:function, looked up from the current folder too."""
    if not name: return None
    import importlib
    module, _, attr = name.partition(":"); sys.path.insert(0, os.getcwd())
    if not attr: raise ValueError(f"--policy {name}: write it as module:function")
    f = importlib.import_module(module)
    for part in attr.split("."):
        if not hasattr(f, part): raise ValueError(f"--policy {name}: {module} has no {attr}")
        f = getattr(f, part)
    if not callable(f): raise ValueError(f"--policy {name}: this is not a function")
    return f
def search(a):
    from .search import search as find
    policy = _policy(a.policy); see = dict(rig=a.rig) if a.rig else dict(cameras=a.cameras, width=a.size[0], height=a.size[1]) if a.cameras else {}; names = a.scenarios[0] if len(a.scenarios) == 1 else a.scenarios
    r = find(policy, names, a.tries, a.seconds, a.worlds, a.seed, a.weather, keep=a.keep, say=print, **see, **(dict(map=a.map) if a.map else {})); os.makedirs(a.out, exist_ok=True); r.save(os.path.join(a.out, "report.json")); print(r)
    for i, f in enumerate(r.failures[:a.videos]): print(r.video(os.path.join(a.out, f"{i:02}_{f.scenario}.mp4"), f, policy))
    print(f"report: {os.path.join(a.out, 'report.json')}")
def replay(a):
    from .search import Report
    r = Report.load(a.report)
    if not 0 <= a.number < len(r.failures): raise ValueError(f"the report has {len(r.failures)} failures, counted from 0")
    print(r.failures[a.number]); print(r.video(a.out, r.failures[a.number], _policy(a.policy), size=a.size))
def export(a):
    from . import models
    if models.kind(a.source) == ".onnx": print(models.export(a.source, a.target, (1, 3, a.size[1], a.size[0]), a.half)); return
    from .neural import Painter
    print(models.export(Painter(a.source, half=False).net, a.target, (1, 3, a.size[1] + -a.size[1] % 8, a.size[0] + -a.size[0] % 8), a.half))
def convert(a):
    from . import osm
    return osm.main([a.source, a.target, *(f for f, on in (("--left-hand", a.left_hand), ("--service", a.service), ("--tracks", a.tracks)) if on), *(["--bounds", *map(str, a.bounds)] if a.bounds else [])])
def map_(a):
    """A map of ours, or a Lanelet2 or OpenDRIVE file, in another format."""
    from .hdmap import Map
    if a.source.lower().endswith(".json"): m = Map.load(a.source)
    else:
        from . import make
        with make(map=None if a.source == "city" else a.source, cameras=None, device="cpu", vehicles=0, pedestrians=0) as env: m = env.map
    print(m, "->", m.save(a.target))
def motion(a):
    from . import make, motion as mo, scenario
    story = scenario.pick() if a.scenario == "all" else getattr(scenario, a.scenario) if a.scenario else None
    with make(worlds=a.worlds, cameras=None, device="cpu", map=a.map, scenario=story, vehicles=a.vehicles, pedestrians=a.pedestrians) as env: d = mo.record(env, a.seconds, seed=a.seed)
    print(f"{mo.save(d, a.folder, a.format, stride=a.stride)} scenarios in {a.folder}")
def serve(a): from . import remote; remote.serve(a.host, a.port, a.token, a.most)
def mcp(a): from . import mcp_server; mcp_server.main(a.http, a.port, a.groups)
def api(a):
    from .http_api import Server
    s = Server(host=a.host, port=a.port, token=a.token, most=a.most, groups=a.groups); print(f"{s.url}  description: {s.url}/openapi.json", flush=True)
    try: s.run()
    except KeyboardInterrupt: pass
    finally: s.http.server_close()
def tools(a):
    import json
    from . import plugins
    from .tools import GROUPS, TOOLS, chosen, schemas
    plugins.load()
    if a.format: print(json.dumps(schemas(a.format, a.groups, a.names), indent=1)); return
    for n in a.names:
        if n not in TOOLS: raise ValueError(plugins.unknown("tool", n, TOOLS))
    if a.names:
        for t in chosen(a.groups, a.names): print(f"{t.name}: {t.about}"); [print(f"  {k}{'' if k in t.schema.get('required', ()) else ' (optional)'}: {v.get('description') or ''}{' one of ' + ', '.join(map(str, v['enum'])) if 'enum' in v else ''}".rstrip(": ")) for k, v in t.schema["properties"].items()]
        return
    for g in dict.fromkeys(t.group for t in chosen(a.groups)): print(f"{g}: {GROUPS.get(g, '')}"); [print(f"  {t.name:<16} {t.about.split('. ')[0].rstrip('.')}") for t in chosen([g])]
def call(a):
    """One tool of a running `streetloom api`, or a file of calls in a world of its own."""
    import base64, json
    from .http_api import Client
    from .tools import TOOLS, Session, to_json
    def given(name, rows):
        out = {}
        for r in rows:
            k, eq, v = r.partition("=")
            if not eq: raise ValueError(f"{r}: write arguments as name=value")
            text = name in TOOLS and TOOLS[name].schema["properties"].get(k, {}).get("type") in ("string", ["string", "null"])
            try: out[k] = v if text else json.loads(v)
            except ValueError: out[k] = v
        return out
    def show(r):
        if isinstance(r, dict) and r.get("type") == "image":
            with open(a.out, "wb") as f: f.write(base64.b64decode(r["data"]))
            r = dict(picture=a.out, width=r.get("width"), height=r.get("height"))
        print(r if isinstance(r, str) else json.dumps(to_json(r), indent=1))
    if bool(a.tool) == bool(a.file): raise ValueError("give the name of a tool, or --file with calls")
    if a.tool: show(Client(a.url, a.token, a.session).call(a.tool, given(a.tool, a.arguments))); return
    with open(a.file, encoding="utf8") as f: calls = json.load(f)
    with Session() as s: r = to_json(s.batch(calls["calls"] if isinstance(calls, dict) else calls)); [show(x.get("result", x.get("error"))) for x in r["results"]]; return 0 if r["done"] == len(r["results"]) and not r["left_out"] else 1
def task(a):
    from . import tasks
    r = tasks.evaluate(_policy(a.policy), None if a.names == ["all"] else a.names, a.seeds, _policy(a.agent), say=print, weather=a.weather, **({"cameras": a.cameras} if a.cameras else {}), **({"map": a.map} if a.map else {})); print(r)
    if a.out: r.save(a.out); print(a.out)
def skills(a):
    from . import skills as k
    if a.do_ == "list": [print(f"{n}: {k.about(n)}") for n in k.names()]
    elif not a.what: raise ValueError("name the guide to show" if a.do_ == "show" else "name the folder, such as .claude/skills")
    elif a.do_ == "show": print(k.read(a.what))
    else: new = k.install(a.what, a.replace); print("\n".join(new) if new else "all there already; --replace writes them again")

def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["check"]: from . import quality; return quality.main(argv[1:])
    if argv[:1] == ["dataset"]: from . import dataset; return dataset.main(argv[1:])      # has its own commands: make, find
    from . import __version__
    p = argparse.ArgumentParser(prog="streetloom", description="A driving simulator made for programs that learn. Documentation: https://github.com/anhduckkzz/streetloom"); p.add_argument("--version", action="version", version=f"streetloom {__version__}"); s = p.add_subparsers(dest="do", required=True, metavar="command")
    def add(f, about, name=None): q = s.add_parser(name or f.__name__, help=about, description=about); q.set_defaults(f=f); return q
    add(doctor, "check that everything streetloom needs is there")
    q = add(download, "download the city data (city) or the weights of a network (natural, cityscapes, vistas)"); q.add_argument("what", nargs="+")
    q = add(names, "list what can be given by name: maps, scenarios, weather, rigs, ..."); q.add_argument("kind", nargs="?"); q.add_argument("--json", action="store_true")
    q = add(init, "write an example configuration"); q.add_argument("file", nargs="?", default="run.toml")
    q = add(run, "drive, and write a dataset, as a configuration file says"); q.add_argument("file"); q.add_argument("--set", action="append", metavar="PART.NAME=VALUE", help="change a setting, such as env.weather=rain")
    q = add(render, "make a picture (.png, .jpg) or a video (.mp4)"); q.add_argument("out"); q.add_argument("--map"); q.add_argument("--weather", default="clear"); q.add_argument("--scenario"); q.add_argument("--cameras", default="front", choices=("front", "surround")); q.add_argument("--rig"); q.add_argument("--size", type=_size, default=(1280, 720)); q.add_argument("--output", default="rgb", choices=("rgb", "depth", "semantic", "instance", "normal", "edges")); q.add_argument("--neural", help="repaint with this network"); q.add_argument("--seed", type=int, default=0); q.add_argument("--after", type=float, default=3., help="seconds to drive first"); q.add_argument("--seconds", type=float, default=10., help="length of a video"); q.add_argument("--vehicles", type=int, default=60); q.add_argument("--pedestrians", type=int, default=60)
    q = add(search, "find the situations in which a driver crashes"); q.add_argument("--policy", metavar="MODULE:FUNCTION", help="called with the observations, returns (worlds, 2) throttle and steering; without it the built-in driver is tried"); q.add_argument("--scenarios", nargs="+", default=["surprises"], help="surprises, accidents, all, or names"); q.add_argument("--tries", type=int, default=500); q.add_argument("--seconds", type=float, default=12., help="length of a try"); q.add_argument("--worlds", type=int, default=32, help="tries at the same time"); q.add_argument("--weather", default="clear", help="a name or random"); q.add_argument("--map"); q.add_argument("--cameras", choices=("front", "surround"), help="pictures for the policy; without it the policy gets numbers only"); q.add_argument("--rig"); q.add_argument("--size", type=_size, default=(640, 360)); q.add_argument("--seed", type=int, default=0); q.add_argument("--keep", type=int, default=12, help="how many failures to report"); q.add_argument("--videos", type=int, default=3); q.add_argument("--out", default="failures")
    q = add(map_, "write a map as Lanelet2 (.osm), OpenDRIVE (.xodr), .geojson or .json", "map"); q.add_argument("source", help="city, the name of a map, or a file: .xodr, .osm (Lanelet2), .json"); q.add_argument("target")
    q = add(motion, "record drives for motion forecasting, or as OpenSCENARIO, OSI or OpenLABEL"); q.add_argument("folder"); q.add_argument("--format", default="waymo", choices=("waymo", "argoverse2", "openscenario", "osi", "openlabel")); q.add_argument("--seconds", type=float, default=60.); q.add_argument("--stride", type=float, help="seconds from the start of one scenario to the next"); q.add_argument("--worlds", type=int, default=8); q.add_argument("--map"); q.add_argument("--scenario", help="a name, or all"); q.add_argument("--vehicles", type=int, default=60); q.add_argument("--pedestrians", type=int, default=60); q.add_argument("--seed", type=int, default=0)
    q = add(replay, "film a failure that search has found"); q.add_argument("report"); q.add_argument("number", type=int); q.add_argument("out"); q.add_argument("--policy", metavar="MODULE:FUNCTION"); q.add_argument("--size", type=_size, default=(960, 540))
    q = add(export, "write a network for neural rendering, or an .onnx file, as .onnx, .engine (TensorRT), .xml (OpenVINO), .ts or .pt2"); q.add_argument("source", help="natural, cityscapes, vistas, a file of weights, or an .onnx file"); q.add_argument("target"); q.add_argument("--size", type=_size, default=(1280, 720)); q.add_argument("--half", action="store_true", help="16 bit numbers, for GPUs")
    q = add(convert, "turn an OpenStreetMap file into an OpenDRIVE map"); q.add_argument("source"); q.add_argument("target"); q.add_argument("--left-hand", action="store_true"); q.add_argument("--service", action="store_true"); q.add_argument("--tracks", action="store_true"); q.add_argument("--bounds", type=float, nargs=4, metavar=("SOUTH", "WEST", "NORTH", "EAST"))
    s.add_parser("check", help="compare labels that others made with the truth (streetloom check --help)")
    s.add_parser("dataset", help="make a dataset, or search in one (streetloom dataset make --help)")
    q = add(serve, "let programs on other machines drive (see streetloom.connect)"); q.add_argument("--host", default="127.0.0.1"); q.add_argument("--port", type=int, default=7077); q.add_argument("--token", help="or in the environment variable STREETLOOM_TOKEN"); q.add_argument("--most", type=int, default=4, help="how many may be connected at once")
    q = add(mcp, "serve the simulator to AI assistants over the Model Context Protocol"); q.add_argument("--http", action="store_true", help="over HTTP on this machine instead of standard input and output"); q.add_argument("--port", type=int, default=7078); q.add_argument("--groups", nargs="+", metavar="GROUP", help="only these groups of tools, see streetloom tools")
    q = add(api, "serve the tools over HTTP, with an OpenAPI description"); q.add_argument("--host", default="127.0.0.1"); q.add_argument("--port", type=int, default=7079); q.add_argument("--token", help="or in the environment variable STREETLOOM_TOKEN"); q.add_argument("--most", type=int, default=4, help="how many sessions may be open at once"); q.add_argument("--groups", nargs="+", metavar="GROUP", help="only these groups of tools")
    q = add(tools, "list the tools for agents, or print their schemas for a language model"); q.add_argument("names", nargs="*", help="show these in full"); q.add_argument("--format", choices=("anthropic", "openai", "openai-responses", "mcp"), help="JSON for this interface"); q.add_argument("--groups", nargs="+", metavar="GROUP")
    q = add(call, "call a tool of a running streetloom api, or run a file of calls"); q.add_argument("tool", nargs="?"); q.add_argument("arguments", nargs="*", metavar="NAME=VALUE"); q.add_argument("--file", help="calls as JSON, as the tool history writes them; needs no server"); q.add_argument("--url", default=os.environ.get("STREETLOOM_URL", "http://127.0.0.1:7079")); q.add_argument("--token"); q.add_argument("--session", default="", help="a name for a world of your own"); q.add_argument("--out", default="look.jpg", help="where a picture goes")
    q = add(task, "try a driver or an agent on tasks with a goal and a score"); q.add_argument("names", nargs="+", help="all, or names"); q.add_argument("--policy", metavar="MODULE:FUNCTION", help="called with the observations, returns throttle and steering; without it the built-in driver is tried"); q.add_argument("--agent", metavar="MODULE:FUNCTION", help="called once for each try with a session, uses its tools"); q.add_argument("--seeds", type=int, default=3); q.add_argument("--weather", default="clear"); q.add_argument("--map"); q.add_argument("--cameras", choices=("front", "surround"), help="pictures for the policy"); q.add_argument("--out", help="write the results as .json")
    q = add(skills, "guides for AI coding agents"); q.add_argument("do_", nargs="?", default="list", choices=("list", "show", "install"), metavar="list|show|install"); q.add_argument("what", nargs="?", help="a name, or the folder to install into"); q.add_argument("--replace", action="store_true")
    a = p.parse_args(argv)
    try: return a.f(a) or 0
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as e: print(f"streetloom: {e}", file=sys.stderr); return 1

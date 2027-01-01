"""A simulator on another machine, or in another process: the one with the GPU serves, the other drives.

    streetloom serve --host 0.0.0.0 --token my-secret                          # on the machine with the GPU

    env = streetloom.connect("gpu-box:7077", token="my-secret", map="region", cameras="front")
    obs = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step([[.3, 0.]])            # as with streetloom.make, always numpy arrays

Each connection has a simulator of its own, which ends with it. Scenarios, rewards, sensors, networks and maps are given by the names the server knows; a map file of yours is sent along.
`env.world(0)` works as usual, so cars and people can be placed from here. `only=("rgb",)` in `connect`, `reset` or `step` sends just these observations, which saves time on slow networks.

The connection is not encrypted. By default the server listens on this machine only; for others it asks for a token, and over networks you do not trust it belongs into an SSH tunnel:
ssh -L 7077:localhost:7077 gpu-box. The messages are JSON and plain numbers, never code. PROTOCOL describes them for clients in other languages.
"""
import hmac, inspect, json, os, socket, struct, tempfile, threading
import numpy as np
from .branching import Branching, Outcome, _options
from .scenario import World

PORT = 7077; VERSION = 1; MOMENTS = 4096; HEAD, BODY = 16 << 20, 64 << 20      # largest header, and largest arrays a client may send, in bytes
PROTOCOL = """A message, in both directions: length of the header (4 bytes, big endian), the header (JSON, UTF-8), then the arrays one after the other (little endian, C order).
The header has "arrays": [[name, type, shape], ...] with types as in numpy ("|u1", "<f4", "<i4", "<i8", ...). Requests have "op"; answers have "ok", and "error" if it is false.
  hello      token, version                 -> version, names
  make       settings, map (array, optional: a file), map_type  -> worlds, cameras, lidars, radars, width, height, dt, cars, people, max_steps, voxels
  reset      seed, worlds, only             -> the observations
  step       actions (array, optional), images, only  -> the observations, _reward, _terminated, _truncated, _flags, _steps, _ego
  weather    values, world      order  world, what, actor, numbers -> actor      actors  world -> rows, about      lanes  world, radius -> lines      stats -> stats
  fly        place, at, yaw, pitch (no place: back on the car)     own_car  on     look  only -> the observations     paint  worn, world -> worn     map -> map (array: JSON)
  save       world, forget (numbers no longer needed)  -> moment (a number)     restore  moment, worlds, images, only  -> the observations
  what_if    names, seconds, world, images, option arrays 0, 1 ... (throttle and steering for each step; none for the built-in driver)  -> outcomes, arrays path.0, pictures.0 ..."""
_SKIP = ("pack", "validate", "device")

def _send(sock, head, arrays=()):
    rows, parts = [], []
    for name, a in arrays:
        a = np.asarray(a); a = a.astype(np.uint8) if a.dtype == bool else a; a = np.ascontiguousarray(a if a.ndim else a.reshape(1)); a = a.astype(a.dtype.newbyteorder("<")) if a.dtype.byteorder == ">" else a; rows.append([name, a.dtype.str, a.shape]); parts.append(memoryview(a.reshape(-1).view(np.uint8)) if a.size else b"")
    h = json.dumps({**head, "arrays": rows}, allow_nan=True).encode(); sock.sendall(struct.pack(">I", len(h)) + h)
    for b in parts: sock.sendall(b)
def _fill(sock, view):
    while len(view):
        n = sock.recv_into(view)
        if not n: raise ConnectionError("the other side closed the connection")
        view = view[n:]
def _receive(sock, most=None):
    b = bytearray(4); _fill(sock, memoryview(b)); n = struct.unpack(">I", b)[0]
    if n > HEAD: raise ConnectionError("this does not speak the protocol of streetloom")
    h = bytearray(n); _fill(sock, memoryview(h)); head = json.loads(h)
    if not isinstance(head, dict): raise ConnectionError("the header is not a table")
    out = {}; total = 0
    for name, kind, shape in head.pop("arrays", ()):
        d = np.dtype(kind)
        if d.kind not in "iuf" or any(int(s) < 0 for s in shape): raise ConnectionError(f"arrays of type {kind} are not allowed")
        size = d.itemsize
        for s in shape: size *= int(s)
        total += size
        if most is not None and total > most: raise ConnectionError("the message is too large")
        a = np.empty(shape, d)
        if a.size: _fill(sock, memoryview(a.reshape(-1).view(np.uint8)))
        out[name] = a
    return head, out
def _flat(obs, only):
    """Lists, as with cameras of different sizes, become rgb.0, rgb.1 ..."""
    for k, v in obs.items():
        if only and k not in only: continue
        if isinstance(v, (list, tuple)): yield from ((f"{k}.{i}", x) for i, x in enumerate(v))
        else: yield k, v
def _nested(arrays):
    out = {}
    for k, v in arrays.items():
        name, _, i = k.partition(".")
        if i: out.setdefault(name, []).append(v)
        else: out[name] = v
    return out

# ---- the side with the GPU
class Server:
    """`token`: what clients must know; needed unless only this machine can connect. `most`: how many may be connected at the same time. Use `serve` or, in a program of your own, `with Server(port=0) as s: ... s.port`."""
    def __init__(self, host="127.0.0.1", port=PORT, token=None, most=4, say=None):
        self.token = token or os.environ.get("STREETLOOM_TOKEN") or None; self.most, self.say = most, say or (lambda text: None); near = host in ("127.0.0.1", "localhost", "::1")
        if not near and not self.token: raise ValueError("others can only connect with a token: give one with --token, or in STREETLOOM_TOKEN")
        self._sock = socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET); self.host, self.port = self._sock.getsockname()[:2]; self._open = set(); self._lock = threading.Lock(); self._over = False
    def run(self):
        """Waits for clients until `close`."""
        while not self._over:
            try: c, who = self._sock.accept()
            except OSError: break
            with self._lock: full = len(self._open) >= self.most; self._open.add(c)
            threading.Thread(target=self._client, args=(c, who, full), daemon=True).start()
    def start(self): threading.Thread(target=self.run, daemon=True).start(); return self
    def close(self):
        self._over = True
        try: self._sock.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        self._sock.close()
        with self._lock:
            for c in list(self._open):
                try: c.shutdown(socket.SHUT_RDWR)
                except OSError: pass
    def __enter__(self): return self.start()
    def __exit__(self, *a): self.close()
    def _client(self, c, who, full):
        env = None; moments = {}; self.say(f"{who[0]} connected")
        try:
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.settimeout(20); head, _ = _receive(c, 0)
            if full: _send(c, dict(ok=False, error="the server is busy, all its places are taken")); return
            if head.get("op") != "hello" or head.get("version") != VERSION: _send(c, dict(ok=False, error=f"this server speaks version {VERSION} of the protocol")); return
            if self.token and not hmac.compare_digest(str(head.get("token") or "").encode(), self.token.encode()): _send(c, dict(ok=False, error="wrong token")); return
            from .plugins import catalog
            _send(c, dict(ok=True, version=VERSION, names=catalog())); c.settimeout(None)
            while True:
                head, arrays = _receive(c, BODY); op = head.pop("op", None)
                try:
                    if op == "make":
                        if env: env.close(); env = None
                        moments.clear(); env = self._make(head, arrays); answer = dict(worlds=env.worlds, cameras=env.camera_list, dt=env.dt, cars=env._cars, people=env._people, max_steps=env.max_steps, voxels=env.voxels, gpu=env.gpu, lidars=env.lidars, radars=env.radars, width=env.width, height=env.height), ()
                    elif env is None: raise ValueError("make a simulator first")
                    else: answer = self._do(env, op, head, arrays, moments)
                    _send(c, dict(ok=True, **answer[0]), answer[1])
                except (ConnectionError, OSError) as e:
                    if isinstance(e, ConnectionError): raise
                    _send(c, dict(ok=False, error=str(e)))
                except Exception as e: _send(c, dict(ok=False, error=f"{e}" if isinstance(e, (ValueError, TypeError, RuntimeError)) else f"{type(e).__name__}: {e}"))
        except (ConnectionError, OSError, ValueError, struct.error, TypeError): pass
        finally:
            if env: env.close()
            c.close()
            with self._lock: self._open.discard(c)
            self.say(f"{who[0]} left")
    def _make(self, head, arrays):
        from . import Env, make, plugins
        k = head.get("settings") or {}; known = [n for n in inspect.signature(Env.__init__).parameters if n not in ("self", *_SKIP)] + ["rig", "rig_scale"]
        for n in k:
            if n not in known: raise ValueError(plugins.unknown("setting", n, known))
        m = k.get("map"); w = k.get("neural"); w = w.get("weights") if isinstance(w, dict) else w
        if m is not None and m not in ("city", *plugins.names("map")): raise ValueError(plugins.unknown("map", m, ("city", *plugins.names("map"))))   # names only: a client may not look round the disk
        if w is not None and w not in plugins.names("network"): raise ValueError(plugins.unknown("network", w, plugins.names("network")))
        if "map" not in arrays: return make(device="cpu", **k)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "map.osm" if head.get("map_type") == "osm" else "map.xodr")
            with open(f, "wb") as o: o.write(arrays["map"].tobytes())
            return make(device="cpu", **{**k, "map": f})
    @staticmethod
    def _do(env, op, head, arrays, moments):
        only = head.get("only"); w = int(head.get("world") or 0)
        if not 0 <= w < env.worlds: raise ValueError(f"there are {env.worlds} worlds")
        if op == "reset": return {}, list(_flat(env.reset(seed=head.get("seed"), worlds=head.get("worlds")), only))
        if op == "step":
            obs, reward, end, cut, info = env.step(arrays.get("actions"), images=bool(head.get("images", True))); return {}, [*_flat(obs, only), ("_reward", reward), ("_terminated", end), ("_truncated", cut), ("_flags", info["flags"]), ("_steps", info["steps"]), ("_ego", info["ego_before_reset"])]
        if op == "weather": env.set_weather(*head["values"], world=head.get("world")); return {}, ()
        if op == "own_car": env.show_own_car(bool(head.get("on", True))); return {}, ()
        if op == "fly": env.fly_to(head.get("place"), head.get("at"), float(head.get("yaw", 0.)), float(head.get("pitch", 0.))); return {}, ()
        if op == "look": return {}, list(_flat(env.look(), only))
        if op == "paint": env.set_paint(float(head["worn"]), head.get("world")) if head.get("worn") is not None else None; return dict(worn=env.worn(w)), ()
        if op == "map": return {}, [("json", np.frombuffer(json.dumps(env.map.raw).encode(), np.uint8))]
        if op == "order": return dict(actor=env.order(w, int(head["what"]), int(head["actor"]), *head["numbers"])), ()
        if op == "actors": x = env.world(w); return {}, [("rows", x.actors), ("about", x._read_about())]
        if op == "lanes": l = env.lanes(w, float(head.get("radius", 80.))); return dict(lines=[[x["kind"], x["lane"]] for x in l]), [(str(i), x["points"]) for i, x in enumerate(l)]
        if op == "save":
            for n in head.get("forget") or (): moments.pop(int(n), None)
            if len(moments) >= MOMENTS: raise ValueError(f"at most {MOMENTS} moments can be kept")
            m = env.save(w); moments[m._number] = m; return dict(moment=m._number), ()
        if op == "restore":
            m = moments.get(int(head["moment"]))
            if m is None: raise ValueError("this moment is gone")
            return {}, list(_flat(env.restore(m, head.get("worlds"), bool(head.get("images", True))), only))
        if op == "what_if":
            if len(head["names"]) > 1000 or not 0 < float(head["seconds"]) <= 600: raise ValueError("at most 1000 options and 600 seconds")
            out = env.what_if({n: arrays.get(str(i)) for i, n in enumerate(head["names"])}, float(head["seconds"]), w, bool(head.get("images"))); send = [(f"path.{i}", o.path) for i, o in enumerate(out)] + [(f"pictures.{i}", np.array(o.pictures)) for i, o in enumerate(out) if o.pictures]
            return dict(outcomes=[{k: v for k, v in o.__dict__.items() if k not in ("path", "pictures")} for o in out]), send
        if op == "stats": return dict(stats=env.stats()), ()
        raise ValueError(f"unknown request {op!r}")
def serve(host="127.0.0.1", port=PORT, token=None, most=4, say=print):
    """Serves until Ctrl+C."""
    s = Server(host, port, token, most, say); say(f"streetloom listens on {s.host}:{s.port}" + (", with a token" if s.token else ", for this machine only"))
    t = threading.Thread(target=s.run, daemon=True); t.start()
    try:
        while t.is_alive(): t.join(.5)
    except KeyboardInterrupt: say("stopped")
    finally: s.close()

# ---- the side that drives
class RemoteEnv(Branching):
    """What `connect` returns: an Env whose simulator runs elsewhere. Observations are numpy arrays of your own, which no later step changes."""
    device = "cpu"
    def __init__(self, address, token=None, only=None, timeout=300., **settings):
        host, _, port = address.rpartition(":") if ":" in address else (address, "", PORT); self._sock = None; self.only = tuple(only) if only else None; self._lock = threading.Lock()
        try: self._sock = socket.create_connection((host.strip("[]"), int(port)), timeout=20)
        except OSError as e: raise ConnectionError(f"no streetloom server at {address}: {e}") from None
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); self._sock.settimeout(timeout)
        try:
            self.names = self._ask("hello", token=token or os.environ.get("STREETLOOM_TOKEN"), version=VERSION)[0]["names"]; send = []; extra = {}
            for k in ("scenario", "reward", "neural"):
                if callable(settings.get(k)): raise TypeError(f"the server cannot run a {k} of yours: give the name of one it knows, or register it there as a plugin")
            m = settings.get("map")
            if m is not None and os.path.isfile(m):
                with open(settings.pop("map"), "rb") as f: send = [("map", np.frombuffer(f.read(), np.uint8))]
                extra["map_type"] = "osm" if os.fspath(m).lower().endswith((".osm", ".json")) else "xodr"
            a, _ = self._ask("make", send, settings=settings, **extra)
        except BaseException: self.close(); raise
        self.worlds, self.camera_list, self.dt, self._cars, self._people, self.max_steps, self.voxels, self.gpu = (a[k] for k in ("worlds", "cameras", "dt", "cars", "people", "max_steps", "voxels", "gpu")); self.lidars, self.radars, self.width, self.height = a.get("lidars"), a.get("radars"), a.get("width"), a.get("height"); self.cameras = len(self.camera_list); self.steps = np.zeros(self.worlds, np.int64); self._worlds = {}; self._gone = []; self._back = None, []
    def _ask(self, op, arrays=(), **head):
        if self._sock is None: raise ConnectionError("the connection is closed")
        with self._lock:
            try: _send(self._sock, dict(op=op, **head), arrays); a, v = _receive(self._sock)
            except (OSError, ValueError) as e: self.close(); raise ConnectionError(f"the connection to the server broke: {e}") from None
        if not a.pop("ok"): raise RuntimeError(a["error"])
        return a, v
    def reset(self, seed=None, worlds=None, only=None):
        obs = _nested(self._ask("reset", seed=None if seed is None else np.asarray(seed).tolist(), worlds=None if worlds is None else np.atleast_1d(worlds).tolist(), only=only or self.only)[1])
        for w in range(self.worlds) if worlds is None else np.atleast_1d(worlds).tolist():
            self.steps[w] = 0
            if w in self._worlds: self._worlds[w]._begin()
        return obs
    def step(self, actions=None, images=True, only=None):
        for w in self._worlds.values(): w._tick()
        send = [] if actions is None else [("actions", np.ascontiguousarray(np.broadcast_to(np.asarray(actions.detach().cpu() if hasattr(actions, "detach") else actions, np.float32), (self.worlds, 2))))]
        v = self._ask("step", send, images=images, only=only or self.only)[1]; r, end, cut, f, n, ego = (v.pop(k) for k in ("_reward", "_terminated", "_truncated", "_flags", "_steps", "_ego")); end, cut = end.astype(bool), cut.astype(bool)
        for w in np.flatnonzero(n < self.steps + 1):
            if int(w) in self._worlds: self._worlds[int(w)]._begin()
        self.steps = n.copy(); return _nested(v), r, end, cut, dict(flags=f, steps=n, ego_before_reset=ego)
    def _ready_to_change(self): self._back = None, []
    def _keep(self, world): gone, self._gone = self._gone, []; return self._ask("save", world=world, forget=gone)[0]["moment"]
    def _put_back(self, number, world): self._back = number, [*self._back[1], world]
    def _look(self, images=True): n, worlds = self._back; return _nested(self._ask("restore", moment=n, worlds=worlds, images=images, only=self.only)[1])
    def _drop(self, number): self._gone.append(number)      # told with the next request: this may be called at any time
    def what_if(self, options, seconds=3., world=0, images=False):
        """As `Env.what_if`; the server does it all, so options are numbers or None, not functions."""
        steps = max(round(seconds / self.dt), 1); options = _options(options, steps)
        if any(callable(o) for _, o in options): raise TypeError("a function cannot be sent to the server: use save, step and restore, or give (throttle, steering)")
        if world in self._worlds and self._worlds[world]._triggers: raise ValueError("the server does not know what you planned with `when` in this world: use save, step and restore")
        a, v = self._ask("what_if", [(str(i), o) for i, (_, o) in enumerate(options) if o is not None], names=[n for n, _ in options], seconds=seconds, world=world, images=images)
        return [Outcome(**o, path=v[f"path.{i}"], pictures=list(v.get(f"pictures.{i}", ()))) for i, o in enumerate(a["outcomes"])]
    def set_weather(self, sky="clear", wet=0., rain=0., fog=0., night=0., world=None): self._ask("weather", values=[sky, wet, rain, fog, night], world=world)
    def fly_to(self, place=None, at=None, yaw=0., pitch=0.): f = lambda v: None if v is None else [float(x) for x in v]; self._ask("fly", place=f(place), at=f(at), yaw=float(yaw), pitch=float(pitch))
    def show_own_car(self, on=True): self._ask("own_car", on=bool(on))
    def look(self): return _nested(self._ask("look", only=self.only)[1])
    def set_paint(self, worn, world=None): self._ask("paint", worn=float(worn), world=world)
    def worn(self, world=0): return self._ask("paint", world=world)[0]["worn"]
    @property
    def map(self):
        if getattr(self, "_map", None) is None: from .hdmap import Map; self._map = Map(np.asarray(self._ask("map")[1]["json"]).tobytes())
        return self._map
    def order(self, world, what, actor=0, *numbers): return self._ask("order", world=world, what=int(what), actor=int(actor), numbers=[None if n is None else float(n) for n in numbers])[0]["actor"]
    def _actors(self, world, rows, about): v = self._ask("actors", world=world)[1]; rows[:] = v["rows"]; about[:] = v["about"]
    def world(self, i=0):
        if not 0 <= i < self.worlds: raise IndexError(f"there are {self.worlds} worlds")
        return self._worlds.get(i) or self._worlds.setdefault(i, World(self, i))
    def lanes(self, world=0, radius=80.): a, v = self._ask("lanes", world=world, radius=radius); return [dict(kind=k, lane=n, points=v[str(i)]) for i, (k, n) in enumerate(a["lines"])]
    def stats(self): return self._ask("stats")[0]["stats"]
    def close(self):
        s, self._sock = self._sock, None
        if s: s.close()
    __del__ = close
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
def connect(address=f"localhost:{PORT}", token=None, only=None, timeout=300., **settings):
    """An Env on the server at `address` ("host:port"). `settings`: as for `streetloom.make`. `only`: send just these observations. `timeout`: seconds to wait for an answer."""
    return RemoteEnv(address, token, only, timeout, **settings)

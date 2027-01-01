"""Drives as data without pictures: who was where at every step, for motion forecasting, planning and exchange with other simulators.

    drives = streetloom.motion.record(env, seconds=20)                  # one or more for each world
    streetloom.motion.save(drives, "out", "waymo")                      # Waymo Open Motion Dataset: scenarios in a TFRecord
    streetloom.motion.save(drives, "out", "argoverse2")                 # Argoverse 2 Motion Forecasting: a folder for each scenario (needs pyarrow)
    drives[0].save("drive.xosc")                                        # OpenSCENARIO 1.1, with the map as OpenDRIVE beside it
    drives[0].save("drive.osi")                                         # ASAM OSI: a trace of GroundTruth messages
    drives[0].save("drive.json")                                        # ASAM OpenLABEL

To drive with your own actions, make a `Recorder(env)` and call its `step` instead of `env.step`. Places are in metres of the map file; a city that repeats is unrolled, so that nobody jumps."""
import json, math, os, struct
import numpy as np
from .hdmap import beside, length, resample
from .scenario import ADULTS, BRAKE_LAMP, FALLEN, FIELDS, KINDS, LEFT_LAMP, RIGHT_LAMP, WRECK

STATE = ("x", "y", "z", "yaw", "slope", "bank", "speed", "acceleration", "lamps", "state", "lane", "s", "lateral")
_AT = [FIELDS.index(n) for n in STATE]; _KIND, _TYPE = FIELDS.index("kind"), FIELDS.index("type"); _SIZE = [FIELDS.index(n) for n in ("length", "width", "height")]
_CLASS = {"truck": "truck", "box": "truck", "minitruck": "truck", **dict.fromkeys(("pickup", "singlecab", "longbed", "parcel", "flatbed", "tipper", "garbage", "tanker", "fire"), "truck"), **dict.fromkeys(("bus", "school", "shuttle", "coach"), "bus"), **dict.fromkeys(("van", "minibus", "panel", "highroof", "ambulance"), "van"), **dict.fromkeys(("motorbike", "motorbike_woman", "scooter", "scooter_woman"), "motorcycle"), "cyclist": "bicycle", "cyclist_woman": "bicycle", "cyclist_child": "bicycle"}
FORMATS = ("waymo", "argoverse2", "openscenario", "osi", "openlabel")

class Track:
    """One traffic participant. `cls`: car, van, truck, bus, motorcycle, bicycle or person; `kind`: more exactly; `size`: length, width, height; `steps`: numbers of the steps at which it was there; `states`: a row of STATE for each of them (z on the ground).
    Fields of STATE can be read as attributes: `track.x`."""
    def __init__(self, id, slot, kind, cls, size): self.id, self.slot, self.kind, self.cls, self.size, self.steps, self.states = id, slot, kind, cls, size, [], []
    def __getattr__(self, n):
        if n in STATE: return np.asarray(self.__dict__["states"])[:, STATE.index(n)]
        raise AttributeError(n)
    def __repr__(self): return f"<{self.kind} {self.id}: steps {self.steps[0]} to {self.steps[-1]}>"
    def velocity(self, dt):
        """Metres per second along x, y and z, from where it was before and is after."""
        p = np.asarray(self.states)[:, :3]
        if len(p) < 2: h, v = p[:, 0] * 0 + self.yaw, self.speed; return np.stack([v * np.cos(h), v * np.sin(h), 0 * v], 1)
        return np.gradient(p, dt, axis=0)

class Drive:
    """What happened in one world between two starts: `tracks` (the ego is the first), `times`, `map`, `dt`, `weather`, `scenario`, `seed`, `events` and `clock`, what the clock of the traffic lights showed at the first step."""
    def __init__(self, env, w, number):
        world = env.world(w); world._stale = True; self.map, self.dt, self.world, self.number, self.clock = env.map, env.dt, w, number, world.time; self.seed, self.weather = env._seeds[w], None; self.scenario = getattr(world, "story", None); self.tracks, self.events, self.times, self._open, self._at, self._now = [], [], [], {}, None, set(); self._lamps = {}; self.hz = 1 / env.dt; self.name = f"drive_{number:05d}"
        from . import WEATHER
        sky = int(world._read_about()[6]); self.weather = WEATHER[sky] if sky >= 0 else "own"
    def __repr__(self): return f"<Drive {self.number}: {len(self.times)} steps, {self.seconds:.1f} s, {len(self.tracks)} participants, {self.weather}>"
    @property
    def seconds(self): return len(self.times) * self.dt
    def _note(self, world, flags=0):
        from .dataset import EVENTS
        world._stale = True; a = world.actors.copy(); size, k = world.size, len(self.times); off = np.array(self.map.origin); p = a[:, 2:4] - off
        if self._at is None: self._at = p[0]
        if world.lights_set: self._lamps[k] = {n: world.light(n) for n in self.map.lights}
        p = p - np.round((p - self._at) / size) * size if self.map.repeats else p; self._at = p[0].copy(); a[:, 2:4] = p; self.times.append(round(k * self.dt, 6))
        for i in np.flatnonzero(a[:, _KIND]):
            t = self._open.get(i); r = a[i]; what = "person" if r[_KIND] == 2 else KINDS[int(r[_TYPE])]
            if t is None or t.steps[-1] != k - 1 or t.kind != ("child" if what == "person" and r[_TYPE] >= ADULTS else what if what != "person" else "adult") or np.hypot(*(r[2:4] - t.states[-1][:2])) > 2 + 2 * self.dt * max(r[8], t.states[-1][6]):
                kind = ("child" if r[_TYPE] >= ADULTS else "adult") if what == "person" else what; t = self._open[i] = Track(len(self.tracks), int(i), kind, "person" if what == "person" else _CLASS.get(what, "car"), tuple(float(v) for v in r[_SIZE])); self.tracks.append(t)
            t.steps.append(k); t.states.append(r[_AT])
        now = {e for i, e in enumerate(EVENTS) if int(flags) >> i & 1}; self.events += [dict(time=self.times[-1], event=e) for e in sorted(now - self._now)]; self._now = now
    def _close(self):
        for t in self.tracks: t.states = np.array(t.states); t.steps = np.array(t.steps)
        return self
    def _speeds(self, t):
        if getattr(t, "_v", None) is None: t.__dict__["_v"] = t.velocity(self.dt)
        return t.__dict__["_v"]
    def color(self, light, step): """What a traffic light shows at a step."""; set_ = self._lamps.get(step); return set_[light] if set_ and light in set_ else self.map.color(light, self.clock + step * self.dt)
    def cut(self, start, stop, hz=None):
        """The part from second `start` to `stop`, at `hz` steps a second."""
        n = max(1, round(1 / self.dt / hz)) if hz else 1
        if hz and abs(n * self.dt * hz - 1) > 1e-6: raise ValueError(f"{hz} steps a second do not go into steps of {self.dt} s")
        a = round(start / self.dt); steps = np.arange(a, min(round(stop / self.dt), len(self.times)), n); d = object.__new__(Drive); d.__dict__.update(self.__dict__); d._lamps = {(k - a) // n: v for k, v in self._lamps.items() if k >= a and (k - a) % n == 0}; d.dt = self.dt * n; d.clock = self.clock + a * self.dt; d.times = [round(i * d.dt, 6) for i in range(len(steps))]; d.tracks = []; d.events = [dict(e, time=round(e["time"] - a * self.dt, 6)) for e in self.events if a * self.dt <= e["time"] < stop]; d.name = f"{self.name}_{round(start * 10):05d}"
        for t in self.tracks:
            ok = np.isin(t.steps, steps)
            if ok.any() or t.slot == 0: q = Track(t.id, t.slot, t.kind, t.cls, t.size); q.steps = (t.steps[ok] - a) // n; q.states = t.states[ok]; d.tracks.append(q)
        return d
    def save(self, path, **k):
        """By the ending: .xosc OpenSCENARIO, .osi OSI trace, .json OpenLABEL."""
        end = os.path.splitext(path)[1].lower(); f = {".xosc": write_openscenario, ".osi": write_osi, ".json": write_openlabel}.get(end)
        if not f: raise ValueError("the ending is .xosc (OpenSCENARIO), .osi (OSI) or .json (OpenLABEL)")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); return f(self, path, **k)

class Recorder:
    """Keeps what happens in every world. `drives` are the finished ones; `close` finishes the rest and returns all."""
    def __init__(self, env): self.env, self.drives, self._now, self._count = env, [], [None] * env.worlds, 0; [self._look(w) for w in range(env.worlds)]
    def _look(self, w, flags=0):
        e = self.env; key = (e._seeds[w], int(e.episode[w])); s = self._now[w]
        if s is None or s[0] != key:
            if s: s[1]._now = set(); self.drives.append(s[1]._close())
            s = self._now[w] = key, Drive(e, w, self._count); self._count += 1; flags = 0
        s[1]._note(e.world(w), flags)
    def step(self, actions=None, images=False):
        """As `env.step`, without pictures unless `images`."""
        out = self.env.step(actions, images=images); f = out[4]["flags"]; f = f.cpu().numpy() if hasattr(f, "cpu") else np.asarray(f); [self._look(w, f[w]) for w in range(self.env.worlds)]; return out
    def close(self): self.drives += [s[1]._close() for s in self._now if s]; self._now = [None] * self.env.worlds; return self.drives
def record(env, seconds=20., policy=None, seed=None):
    """Starts all worlds anew, drives for so long with `policy(observation)` or the autopilot, and returns the drives."""
    obs = env.reset(seed=seed); r = Recorder(env)
    for _ in range(round(seconds / env.dt)): obs = r.step(policy(obs) if policy else None, images=policy is not None)[0]
    return r.close()

# ---- protobuf, by hand: a few messages do not need a compiler
def _var(n):
    n &= (1 << 64) - 1; out = bytearray()
    while n > 127: out.append(n & 127 | 128); n >>= 7
    out.append(n); return bytes(out)
class F32(float): """A number of type float; others are double."""
def P(*fields):
    """A message from pairs of number and value: int and bool, float (double), F32, str, bytes (a message), or a list for repeated fields. None is left out."""
    out = []
    for n, v in fields:
        for x in v if isinstance(v, (list, tuple)) else (v,):
            if x is None: continue
            if isinstance(x, F32): out.append(_var(n << 3 | 5) + struct.pack("<f", x))
            elif isinstance(x, (float, np.floating)): out.append(_var(n << 3 | 1) + struct.pack("<d", x))
            elif isinstance(x, (int, np.integer, np.bool_)): out.append(_var(n << 3) + _var(int(x)))
            else: x = x.encode() if isinstance(x, str) else x; out.append(_var(n << 3 | 2) + _var(len(x)) + x)
    return b"".join(out)
def packed(v): return b"".join(_var(int(x)) for x in v)
_CRC = []
def _crc(data):
    if not _CRC:
        for i in range(256):
            c = i
            for _ in range(8): c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
            _CRC.append(c)
    c = 0xFFFFFFFF; t = _CRC
    for b in data: c = t[(c ^ b) & 255] ^ c >> 8
    c ^= 0xFFFFFFFF; return ((c >> 15 | c << 17) + 0xA282EAD8) & 0xFFFFFFFF
def tfrecord(f, data): n = struct.pack("<Q", len(data)); f.write(n + struct.pack("<I", _crc(n)) + data + struct.pack("<I", _crc(data)))

# ---- motion forecasting
def _windows(drives, seconds, stride):
    for d in drives:
        a = 0.
        while a + seconds <= d.seconds + 1e-6: yield d.cut(a, a + seconds, 10.); a += stride or seconds
def _moving(d, now, last, reach=75., most=8):
    """Whom to predict: they are there from now to the end and get somewhere, the nearest first."""
    e = d.tracks[0]; me = e.states[now, :2]; out = []
    for i, t in enumerate(d.tracks[1:], 1):
        k = np.searchsorted(t.steps, now)
        if k >= len(t.steps) or t.steps[k] != now or t.steps[-1] != last or t.steps[-1] - now != len(t.steps) - 1 - k: continue
        p = t.states[k:, :2]; far = np.hypot(*(p[0] - me)); gone = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        if far < reach and gone > (2 if t.cls == "person" else 5): h = np.unwrap(t.states[k:, 3]); out.append((far, i, k, gone, abs(h[-1] - h[0])))
    out.sort(); cars, rest = ([q for q in out if (d.tracks[q[1]].cls == "person") == w] for w in (False, True)); n = max(most - len(rest), most * 5 // 8); return sorted(cars[:n] + rest[:most - min(n, len(cars))])          # those who drive first: people on foot are many
_LINE = {("dashed", "white"): 1, ("solid", "white"): 2, ("double_solid", "white"): 3, ("dashed", "yellow"): 4, ("double_dashed", "yellow"): 5, ("solid", "yellow"): 6, ("double_solid", "yellow"): 7, ("solid_dashed", "yellow"): 8, ("dashed_solid", "yellow"): 8, ("double_dashed", "white"): 1, ("solid_dashed", "white"): 2, ("dashed_solid", "white"): 2, ("dots", "white"): 1, ("dots", "yellow"): 4}
def waymo(d, now=10, radius=150.):
    """A scenario as a serialized `waymo.open_dataset.Scenario`. `now`: the step that is the present."""
    me = d.tracks[0].states[now, :2]; view = d.map.near(*me, radius); lanes = {l["id"]: l for l in view["lanes"]}; pts = lambda n, p: (n, [P((1, float(x)), (2, float(y)), (3, float(z))) for x, y, z in p]); fine = lambda p, s=.5: resample(p, max(2, math.ceil(length(p) / s) + 1)); num = lambda k: k + 1; base = max(d.map.lanes) + 2
    n = len(d.times); tracks = []
    for t in d.tracks:
        v = t.velocity(d.dt) if len(t.steps) else np.zeros((0, 3)); states = [P((11, 0))] * n
        if len(t.steps) == 0 or np.hypot(*(t.states[:, :2] - d.tracks[0].states[np.clip(t.steps, 0, n - 1), :2]).T).min() > radius: tracks.append(None); continue
        for i, k in enumerate(t.steps): s = t.states[i]; states[k] = P((2, s[0]), (3, s[1]), (4, s[2] + t.size[2] / 2), *((q, F32(w)) for q, w in zip((5, 6, 7), t.size)), (8, F32(math.remainder(s[3], 2 * math.pi))), (9, F32(v[i, 0])), (10, F32(v[i, 1])), (11, 1))
        tracks.append(P((1, t.id + 1), (2, 2 if t.cls == "person" else 3 if t.cls == "bicycle" else 1), (3, states)))
    where = {i: j for j, i in enumerate(i for i, t in enumerate(tracks) if t is not None)}; features, k = [], base; lines = {}
    for m in view["marks"]:
        if m["kind"] == "line":
            features.append(P((1, k), (4, P((1, _LINE.get((m["style"], m["color"]), 0)), pts(2, fine(m["points"]))))))
            for s, o in (("left", "right"), ("right", "left")):
                if m[s] in lanes: lines.setdefault(m[s], []).append((k, _LINE.get((m["style"], m["color"]), 0), m["points"]))
            k += 1
    for c in view["crossings"]: features.append(P((1, k), (8, P(pts(1, c["outline"]))))); k += 1
    for l in view["lanes"]:
        p = fine(l["points"]); bounds = {13: [], 14: []}
        for q, kind, m in lines.get(l["id"], []):
            a, b = (int(np.linalg.norm(p[:, :2] - e[:2], axis=1).argmin()) for e in (m[0], m[-1])); mid = p[(a + b) // 2]; e = p[min((a + b) // 2 + 1, len(p) - 1)] - p[max((a + b) // 2 - 1, 0)]; near = m[np.linalg.norm(m[:, :2] - mid[:2], axis=1).argmin()] - mid; bounds[13 if e[0] * near[1] - e[1] * near[0] > 0 else 14].append(P((1, min(a, b)), (2, max(a, b)), (3, q), (4, kind)))
        side = {}
        for s, f in (("left", 11), ("right", 12)):
            b = l[s]
            if b and b["same_direction"] and b["lane"] in lanes: o = fine(lanes[b["lane"]]["points"]); side[f] = P((1, num(b["lane"])), (2, 0), (3, len(p) - 1), (4, 0), (5, len(o) - 1))
            elif not b and l["junction"] is None: features.append(P((1, k), (5, P((1, 1), pts(2, fine(beside(l["points"], l["width"] / 2 * (1 if s == "left" else -1)))))))); k += 1
        link = lambda v: packed([num(i) for i in v if i in lanes]) or None
        features.append(P((1, num(l["id"])), (3, P((1, l["speed_limit"] / .44704 if l["speed_limit"] else None), (2, 2), (3, l["junction"] is not None), pts(8, p), (9, link(l["prev"])), (10, link(l["next"])), (11, side.get(11)), (12, side.get(12)), (13, bounds[13]), (14, bounds[14])))))
        if any(o in lanes and lanes[o]["rule"] == "stop" for o in l["next"]): e = l["points"][-1]; q = min((g["point"] for g in view["signs"] if g["type"] == "stop"), key=lambda g: np.linalg.norm(g - e), default=e); q = q if np.linalg.norm(q - e) < 15 else e; features.append(P((1, k), (7, P((1, [num(l["id"])]), (2, P((1, float(q[0])), (2, float(q[1])), (3, float(q[2])))))))); k += 1
    lit = [(i, w) for i, v in d.map.governs.items() for w in v if w in lanes]; done = {}
    for i, w in lit: done.setdefault(w, i)
    dynamic = [P((1, [P((1, num(w)), (2, dict(red=4, yellow=5, green=6)[d.color(i, s)]), (3, P(*((q + 1, float(v)) for q, v in enumerate(lanes[w]["points"][0]))))) for w, i in done.items()])) for s in range(n)]
    want = [P((1, where[i]), (2, 2 if turn > .5 else 1)) for _, i, _, _, turn in _moving(d, now, n - 1) if i in where]
    return P((5, d.name), (1, [float(t) for t in d.times]), (10, now), (2, [t for t in tracks if t is not None]), (7, dynamic), (8, features), (6, where[0]), (11, want))
_MARK2 = {"solid": "SOLID", "dashed": "DASHED", "double_solid": "DOUBLE_SOLID", "double_dashed": "DOUBLE_DASH", "solid_dashed": "SOLID_DASH", "dashed_solid": "DASH_SOLID", "dots": "DASHED"}
def argoverse2(d, folder, observed=50, radius=150.):
    """Writes `scenario_<id>.parquet` and `log_map_archive_<id>.json`. Returns False when nobody is worth predicting."""
    try: import pyarrow as pa, pyarrow.parquet as pq
    except ImportError: raise ImportError("argoverse2 needs pyarrow (pip install pyarrow)") from None
    n = len(d.times); pick = _moving(d, observed - 1, n - 1, reach=100.)
    pick = [q for q in pick if q[2] >= observed - 1]                       # seen from the first step on
    if not pick: return False
    focal = max(pick, key=lambda q: q[3] + 40 * q[4])[1]; score = {q[1] for q in pick}; cols = {k: [] for k in ("observed", "track_id", "object_type", "object_category", "timestep", "position_x", "position_y", "heading", "velocity_x", "velocity_y")}; name = lambda i: "AV" if i == 0 else str(d.tracks[i].id); me = d.tracks[0].states
    for i, t in enumerate(d.tracks):
        ok = np.hypot(*(t.states[:, :2] - me[t.steps, :2]).T) < radius if len(t.steps) else np.zeros(0, bool)
        if not ok.any(): continue
        v = t.velocity(d.dt); wreck = t.cls in ("bicycle", "motorcycle") and int(t.states[-1, 9]) & WRECK; kind = "riderless_bicycle" if wreck else dict(person="pedestrian", bicycle="cyclist", motorcycle="motorcyclist", bus="bus").get(t.cls, "vehicle"); full = ok.all() and len(t.steps) == n; cat = 3 if i == focal else 2 if i in score and full else 1 if full else 0
        for j in np.flatnonzero(ok): s = t.states[j]; [cols[k].append(x) for k, x in zip(cols, (bool(t.steps[j] < observed), name(i), kind, cat, int(t.steps[j]), float(s[0]), float(s[1]), math.remainder(float(s[3]), 2 * math.pi), float(v[j, 0]), float(v[j, 1])))]
    m = len(cols["timestep"]); start = 1_600_000_000_000_000_000 + d.number * 10 ** 12; id = d.name; os.makedirs(folder, exist_ok=True); table = {**cols, **{k: [v] * m for k, v in dict(scenario_id=id, start_timestamp=start, end_timestamp=start + round(d.times[-1] * 1e9), num_timestamps=n, focal_track_id=name(focal), city="streetloom").items()}}; pq.write_table(pa.table(table), os.path.join(folder, f"scenario_{id}.parquet"))
    with open(os.path.join(folder, f"log_map_archive_{id}.json"), "w") as f: json.dump(argoverse_map(d.map, *me[observed - 1, :2], radius), f)
    return True
def argoverse_map(m, x, y, radius=150., longest=25.):
    """The map around a place as Argoverse 2 stores it: lane segments, drivable areas, pedestrian crossings. Lanes are cut into pieces of at most `longest` metres, because its tools draw every segment with ten points."""
    from .standards import _st
    view = m.near(x, y, radius); lanes = {l["id"]: l for l in view["lanes"]}; xyz = lambda p: [dict(x=round(float(a), 3), y=round(float(b), 3), z=round(float(c), 3)) for a, b, c in p]; seg, area, marks, parts = {}, {}, {}, {}
    count = lambda k: max(1, math.ceil(length(m.lanes[k]["points"]) / longest)); name = lambda k, i: k * 1000 + i
    for q in view["marks"]:
        if q["kind"] == "line":
            for s in ("left", "right"):
                if q[s] in lanes: marks.setdefault(q[s], []).append(q)
    for k, l in lanes.items():
        n = count(k); p = l["points"]; each = max(1, math.ceil((len(p) - 1) / n)); p = resample(p, n * each + 1); edge = {s: beside(p, l["width"] / 2 * f) for s, f in (("left", 1), ("right", -1))}
        for i in range(n):
            c = slice(i * each, (i + 1) * each + 1)
            if np.linalg.norm(p[c, :2] - (x, y), axis=1).min() < radius: parts[k, i] = p[c], {s: e[c] for s, e in edge.items()}
    for (k, i), (p, edge) in parts.items():
        l, j = lanes[k], name(k, i); last = i == count(k) - 1; mid = (p[(len(p) - 1) // 2] + p[len(p) // 2]) / 2; kind, side = {}, {}
        for s, e in edge.items():                                                                # what is painted on this border, and which piece lies beyond it
            c = (e[(len(e) - 1) // 2] + e[len(e) // 2]) / 2; far = [(float(np.hypot(*(_foot(q["points"], c) - c[:2]))), n) for n, q in enumerate(marks.get(k, []))]; d, w = min(far, default=(9., 0))
            kind[s] = f"{_MARK2[marks[k][w]['style']]}_{marks[k][w]['color'].upper()}" if d < 1.2 else "NONE"
            o = l[s]["lane"] if l[s] else None; side[s] = None
            if o in lanes: at = _st(lanes[o]["points"], mid)[0] / max(length(lanes[o]["points"]), 1e-6); t = min(int(at * count(o)), count(o) - 1); side[s] = name(o, t) if (o, t) in parts else None
        seg[str(j)] = dict(id=j, is_intersection=l["junction"] is not None, lane_type="VEHICLE", left_lane_boundary=xyz(edge["left"]), left_lane_mark_type=kind["left"], right_lane_boundary=xyz(edge["right"]), right_lane_mark_type=kind["right"], successors=[name(o, 0) for o in l["next"]] if last else [j + 1],
            predecessors=[name(o, count(o) - 1) for o in l["prev"]] if i == 0 else [j - 1], right_neighbor_id=side["right"], left_neighbor_id=side["left"], centerline=xyz(p)); area[str(j)] = dict(id=j, area_boundary=xyz(np.concatenate([edge["left"], edge["right"][::-1]])))
    return dict(pedestrian_crossings={str(c["id"]): dict(id=c["id"], edge1=xyz(c["outline"][:2]), edge2=xyz(c["outline"][[3, 2]])) for c in view["crossings"]}, lane_segments=seg, drivable_areas=area)
def _foot(p, at):
    """The point of a line that is nearest to a place."""
    a, d = p[:-1, :2], np.diff(p[:, :2], axis=0); t = np.clip(((at[:2] - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1); q = a + d * t[:, None]; return q[int(np.linalg.norm(q - at[:2], axis=1).argmin())]

def save(drives, folder, format="waymo", stride=None, val=.2, **k):
    """Writes drives into `folder`. waymo: 9.1 s each, 1.1 s of them known; argoverse2: 11 s, 5 s known; both at 10 steps a second. `stride`: seconds from the start of one scenario to the next, by default as long as one is. `val`: share for validation.
    openscenario, osi, openlabel: a file for each drive. Returns how many were written."""
    if format not in FORMATS: raise ValueError(f"unknown format {format!r}; choose from {FORMATS}")
    drives = [drives] if isinstance(drives, Drive) else list(drives); os.makedirs(folder, exist_ok=True); part = lambda i: "validation" if val and math.floor((i + 1) * val + 1e-9) > math.floor(i * val + 1e-9) else "training"; order = {d.number: part(i) for i, d in enumerate(drives)}; count = 0
    if format == "waymo":
        files = {}
        try:
            for d in _windows(drives, 9.1, stride):
                s = order[d.number]; files[s] = files.get(s) or open(os.path.join(folder, f"{s}.tfrecord-00000-of-00001"), "wb"); tfrecord(files[s], waymo(d, **k)); count += 1
        finally: [f.close() for f in files.values()]
    elif format == "argoverse2":
        for d in _windows(drives, 11., stride): count += argoverse2(d, os.path.join(folder, dict(training="train", validation="val")[order[d.number]], d.name), **k)
    else:
        for d in drives: d.save(os.path.join(folder, d.name + dict(openscenario=".xosc", osi=".osi", openlabel=".json")[format]), **k); count += 1
    return count

# ---- OpenSCENARIO
_CATEGORY = dict(car="car", van="van", truck="truck", bus="bus", motorcycle="motorbike", bicycle="bicycle")
_WEATHER = dict(clear=("free", 0., 100000.), rain=("overcast", .6, 5000.), wet=("cloudy", 0., 20000.), fog=("overcast", 0., 150.), snow=("overcast", .5, 800.), overcast=("overcast", 0., 20000.), cloudy=("cloudy", 0., 50000.))
def _home(d, xy):
    """Places on the unrolled map back onto the file of the map."""
    if not d.map.repeats: return xy
    o = np.array(d.map.origin); return (xy + o) % d.map.size - o
def write_openscenario(d, path, road=None, hz=10., version=(1, 1)):
    """OpenSCENARIO XML: everybody follows a polyline with times, and the lights keep theirs. `road`: name of an OpenDRIVE file that is already there; without it the map is written beside the scenario. In a city that repeats, whoever crosses
    its edge ends there and comes back as somebody else, and the scenario ends when the ego does."""
    from xml.sax.saxutils import quoteattr as q; from .standards import write_opendrive
    ids = {}; base = os.path.splitext(path)[0]
    if road is None: road = base + ".xodr"; write_opendrive(d.map, road, signals=ids); road = os.path.basename(road)
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as t: write_opendrive(d.map, os.path.join(t, "map.xodr"), signals=ids)      # the same map gives the same numbers
    step = max(1, round(1 / d.dt / hz)); parts, stop = [], d.times[-1]
    for t in d.tracks:
        xy = _home(d, t.states[:, :2]); cuts = [0, *(np.flatnonzero(np.linalg.norm(np.diff(xy, axis=0), axis=1) > 50) + 1), len(xy)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 2: continue
            k = np.unique(np.r_[np.arange(a, b, step), b - 1]); s = t.states[k].copy(); s[:, :2] = xy[k]; s[:, 3] = np.unwrap(s[:, 3]); parts.append((t, t.steps[k] * d.dt, s))
            if t.slot == 0: stop = float(t.steps[b - 1] * d.dt); break
    f = lambda v: f"{float(v):.4f}".rstrip("0").rstrip("."); names = []; out = []; first = parts[0]; parts = [first] + [p for p in parts[1:] if p[1][0] < stop - d.dt]
    where = lambda s: f'<Position><WorldPosition x="{f(s[0])}" y="{f(s[1])}" z="{f(s[2])}" h="{f(s[3])}" p="{f(-s[4])}" r="{f(s[5])}"/></Position>'
    for i, (t, _, s) in enumerate(parts):
        name = "ego" if i == 0 else f"{t.kind}_{i}"; names.append(name); l, w, h = t.size; box = f'<BoundingBox><Center x="0" y="0" z="{f(h / 2)}"/><Dimensions width="{f(w)}" length="{f(l)}" height="{f(h)}"/></BoundingBox>'; more = f'<Properties><Property name="type" value={q(t.kind)}/></Properties>'
        if t.cls == "person": out.append(f'<ScenarioObject name="{name}"><Pedestrian name="{t.kind}" mass="{35 if t.kind == "child" else 75}" model="{t.kind}" pedestrianCategory="pedestrian"><ParameterDeclarations/>{box}{more}</Pedestrian></ScenarioObject>'); continue
        r = min(.35, h / 3); axle = lambda n, x, steer: f'<{n} maxSteering="{steer}" wheelDiameter="{f(2 * r)}" trackWidth="{f(w * .85)}" positionX="{f(x)}" positionZ="{f(r)}"/>'
        out.append(f'<ScenarioObject name="{name}"><Vehicle name="{t.kind}" vehicleCategory="{_CATEGORY[t.cls]}"><ParameterDeclarations/>{box}<Performance maxSpeed="70" maxAcceleration="5" maxDeceleration="10"/><Axles>{axle("FrontAxle", l * .3, .6)}{axle("RearAxle", -l * .3, 0)}</Axles>{more}</Vehicle></ScenarioObject>')
    act, init, acts = [], [], []
    for name, (t, when, s) in zip(names, parts):
        if when[0] <= 0: init.append(f'<Private entityRef="{name}"><PrivateAction><TeleportAction>{where(s[0])}</TeleportAction></PrivateAction><PrivateAction><LongitudinalAction><SpeedAction><SpeedActionDynamics dynamicsShape="step" value="0" dynamicsDimension="time"/><SpeedActionTarget><AbsoluteTargetSpeed value="{f(s[0, 6])}"/></SpeedActionTarget></SpeedAction></LongitudinalAction></PrivateAction></Private>')
        begin = lambda n: f'<StartTrigger><ConditionGroup><Condition name="{n}" delay="0" conditionEdge="none"><ByValueCondition><SimulationTimeCondition value="{f(when[0])}" rule="{"greaterOrEqual" if version >= (1, 1) else "greaterThan"}"/></ByValueCondition></Condition></ConditionGroup></StartTrigger>'
        path_ = f'<Trajectory name="path of {name}" closed="false"><ParameterDeclarations/><Shape><Polyline>' + "".join(f'<Vertex time="{f(a)}">{where(b)}</Vertex>' for a, b in zip(when, s)) + "</Polyline></Shape></Trajectory>"
        path_ = f'<TrajectoryRef>{path_}</TrajectoryRef>' if version >= (1, 1) else path_; follow = '<TrajectoryFollowingMode followingMode="position"/>'; events = [f'<Event name="follow {name}" priority="overwrite" maximumExecutionCount="1"><Action name="follow"><PrivateAction><RoutingAction><FollowTrajectoryAction>' + ("" if version >= (1, 1) else path_) + ('<TimeReference><Timing domainAbsoluteRelative="absolute" scale="1" offset="0"/></TimeReference>' + ('' if version >= (1, 1) else follow)) + (path_.replace("<TrajectoryRef>", follow + "<TrajectoryRef>", 1) if version >= (1, 1) else "") + f'</FollowTrajectoryAction></RoutingAction></PrivateAction></Action>{begin("start")}</Event>']
        if when[0] > 0: events.insert(0, f'<Event name="enter {name}" priority="overwrite" maximumExecutionCount="1"><Action name="enter"><GlobalAction><EntityAction entityRef="{name}"><AddEntityAction>{where(s[0])}</AddEntityAction></EntityAction></GlobalAction></Action>{begin("enter")}</Event>')
        if when[-1] < stop - 2 * d.dt: events.append(f'<Event name="leave {name}" priority="overwrite" maximumExecutionCount="1"><Action name="leave"><GlobalAction><EntityAction entityRef="{name}"><DeleteEntityAction/></EntityAction></GlobalAction></Action><StartTrigger><ConditionGroup><Condition name="leave" delay="0" conditionEdge="none"><ByValueCondition><SimulationTimeCondition value="{f(when[-1])}" rule="greaterThan"/></ByValueCondition></Condition></ConditionGroup></StartTrigger></Event>')
        acts.append(f'<ManeuverGroup name="group of {name}" maximumExecutionCount="1"><Actors selectTriggeringEntities="false"><EntityRef entityRef="{name}"/></Actors><Maneuver name="drive of {name}">{"".join(events)}</Maneuver></ManeuverGroup>')
    lights = []
    for j in d.map.junctions.values():
        mine = [(k, sid) for k, sid in ids.items() if d.map.lights[k]["junction"] == j["id"]]
        if not mine: continue
        cycle = j["phases"] * 18.; edge = sorted({0., cycle, *(round((p * 18. + e - (d.clock + j["offset"])) % cycle, 6) for p in range(j["phases"]) for e in (0., 13., 16.))}); show = dict(green="off;off;on", yellow="off;on;off", red="on;off;off"); lights.append(f'<TrafficSignalController name="junction {j["id"] + 1}">' + "".join(f'<Phase name="{i}" duration="{f(b - a)}">' + "".join(f'<TrafficSignalState trafficSignalId="{sid}" state="{show[d.map.color(k, d.clock + (a + b) / 2)]}"/>' for k, sid in mine) + "</Phase>" for i, (a, b) in enumerate(zip(edge[:-1], edge[1:])) if b - a > 1e-6) + "</TrafficSignalController>")
    sky = next((v for k, v in _WEATHER.items() if k in d.weather), _WEATHER["clear"]); snow = "snow" in d.weather; environment = f'<GlobalAction><EnvironmentAction><Environment name={q(d.weather)}><ParameterDeclarations/><TimeOfDay animation="false" dateTime="2020-06-21T{"23" if "night" in d.weather else "19" if "dusk" in d.weather or "sunset" in d.weather else "12"}:00:00"/><Weather cloudState="{sky[0]}"><Sun azimuth="3.14" elevation="{"-0.5" if "night" in d.weather else "0.9"}" intensity="{"0" if "night" in d.weather else "50000"}"/><Fog visualRange="{f(sky[2])}"/><Precipitation precipitationType="{"snow" if snow else "rain" if sky[1] else "dry"}" ' + (f'precipitationIntensity="{f(sky[1] * 20)}"' if version >= (1, 1) else f'intensity="{sky[1]}"') + f'/></Weather><RoadCondition frictionScaleFactor="{.35 if snow else .7 if sky[1] or "wet" in d.weather else 1}"/></Environment></EnvironmentAction></GlobalAction>'
    about = q(f"{d.scenario or 'traffic'}, {d.weather}, seed {d.seed}")
    text = f'<?xml version="1.0" encoding="UTF-8"?>\n<OpenSCENARIO>\n<FileHeader revMajor="{version[0]}" revMinor="{version[1]}" date="2020-01-01T00:00:00" description={about} author="Streetloom"/>\n<ParameterDeclarations/>\n<CatalogLocations/>\n<RoadNetwork><LogicFile filepath={q(road)}/>' + (f'<TrafficSignals>{"".join(lights)}</TrafficSignals>' if lights else "") + "</RoadNetwork>\n<Entities>\n" + "\n".join(out) + "\n</Entities>\n<Storyboard>\n<Init><Actions>" + environment + "\n" + "\n".join(init) + '\n</Actions></Init>\n<Story name="drive"><ParameterDeclarations/><Act name="drive">\n' + "\n".join(acts) + f'\n<StartTrigger><ConditionGroup><Condition name="begin" delay="0" conditionEdge="none"><ByValueCondition><SimulationTimeCondition value="0" rule="{"greaterOrEqual" if version >= (1, 1) else "greaterThan"}"/></ByValueCondition></Condition></ConditionGroup></StartTrigger>\n</Act></Story>\n<StopTrigger><ConditionGroup><Condition name="end" delay="0" conditionEdge="none"><ByValueCondition><SimulationTimeCondition value="{f(stop)}" rule="greaterThan"/></ByValueCondition></Condition></ConditionGroup></StopTrigger>\n</Storyboard>\n</OpenSCENARIO>\n'
    with open(path, "w", encoding="utf8", newline="\n") as g: g.write(text)
    return path

# ---- OSI
_VEHICLE = dict(suv=4, van=6, pickup=4, truck=7, bus=12, motorcycle=10, bicycle=11, mini=2, kei=2, compact=3, hatch=3, hothatch=3)
_SIGN = {"stop": (17, None), "yield": (16, None), "speed_limit_30": (52, 30.), "speed_limit_40": (52, 40.), "speed_limit_50": (52, 50.), "no_entry": (44, None), "no_parking": (64, None), "parking": (74, None), "pedestrian_crossing": (87, None)}
def _v3(x, y, z=0.): return P((1, float(x)), (2, float(y)), (3, float(z)))
def _turn(yaw, pitch=0., roll=0.): return P((1, float(roll)), (2, float(pitch)), (3, float(yaw)))
def osi_map(d):
    """What does not move, once: signs, markings, borders and lanes, as fields of a GroundTruth. Numbers: lanes from 1, lines from 200000, signs from 400000, crossings and arrows from 500000, lights from 600000."""
    m = d.map; off = np.array([*m.origin, 0.]); id = lambda n: P((1, int(n))); out = []; line = lambda p, **k: [P((1, _v3(*q)), *((n, k[a]) for n, a in ((2, "width"), (4, "dash")) if a in k)) for q in p]; LANE, LINE, SIGN, MARK = 1, 200_000, 400_000, 500_000; side = {}; flat = lambda a, b, c: P((1, P((1, float(np.linalg.norm(a))), (2, float(np.linalg.norm(b))), (3, 0.))), (2, _v3(*c)), (3, _turn(math.atan2(a[1], a[0]))))
    for q in m.marks:
        p = q["points"] - off
        if q["kind"] == "line":
            kind = {"dashed": 4, "double_dashed": 4, "dots": 5}.get(q["style"], 3); out.append((9, P((1, id(LINE + q["id"])), (2, line(p, width=float(q["width"]))), (3, P((1, kind), (2, 4 if q["color"] == "yellow" else 3)))))); [side.setdefault(q[s], []).append((LINE + q["id"], p)) for s in ("left", "right") if q[s] in m.lanes]
        elif q["kind"] != "crosswalk":
            c = p[:, :3].mean(0); a, b = p[1] - p[0], p[-1] - p[0]; out.append((8, P((1, id(MARK + 50_000 + q["id"])), (2, flat(a, b, c)), (3, P((1, 6 if q["kind"] == "stop_line" else 5), (3, 3 if q["color"] == "yellow" else 2))))))
    for c in m.crossings: o = c["outline"] - off; out.append((8, P((1, id(MARK + c["id"])), (2, flat(o[1] - o[0], o[3] - o[0], o.mean(0))), (3, P((1, 2), (2, 87), (3, 2), (6, [id(LANE + k) for k in c["lanes"]]))))))
    for s in m.signs.values():
        if s["type"] in _SIGN: kind, v = _SIGN[s["type"]]; p = np.array(s["point"]) - off; stand = P((1, P((1, .02), (2, .7), (3, .7))), (2, _v3(p[0], p[1], p[2] + 2.2)), (3, _turn(math.remainder(s["yaw"] - math.pi / 2, 2 * math.pi)))); out.append((6, P((1, id(SIGN + len(out))), (2, P((1, stand), (2, P((1, 2), (2, kind), (3, P((1, v), (2, 3)) if v else None))))))))
    n = LINE + 100_000
    for k, l in m.lanes.items():
        p = l["points"] - off; have = {"left": [], "right": []}
        for i, q in side.get(k, []): c = p[np.linalg.norm(p[:, :2] - q[len(q) // 2, :2], axis=1).argmin()]; j = min(np.linalg.norm(p[:, :2] - c[:2], axis=1).argmin(), len(p) - 2); t = p[j + 1] - p[j]; e = q[len(q) // 2] - c; have["left" if t[0] * e[1] - t[1] * e[0] > 0 else "right"].append(i)
        for s in have:
            if not have[s]: out.append((9, P((1, id(n)), (2, line(beside(p, l["width"] / 2 * (1 if s == "left" else -1)))), (3, P((1, 2 if l[s] or l["junction"] is not None else 6), (2, 2)))))); have[s].append(n); n += 1
        near = lambda s: id(LANE + l[s]["lane"]) if l[s] else None; pairs = [P((1, id(LANE + a)), (2, id(LANE + b))) for a in l["prev"] for b in l["next"]] or [P((1, id(LANE + a))) for a in l["prev"]] or [P((2, id(LANE + b))) for b in l["next"]]
        out.append((10, P((1, id(LANE + k)), (2, P((1, 4 if l["junction"] is not None else 2), (3, [_v3(*q) for q in p]), (4, 1), (5, near("left")), (6, near("right")), (7, pairs), (8, [id(i) for i in have["right"]]), (9, [id(i) for i in have["left"]]), (12, 2))))))
    return out
def osi(d, i, static=(), radius=200.):
    """The GroundTruth of one step: everybody and every light within `radius` metres of the ego."""
    ego = d.tracks[0].states[min(i, len(d.tracks[0].steps) - 1), :2]
    t = d.times[i]; id = lambda n: P((1, int(n))); LANE, LIGHT, WHO = 1, 600_000, 700_000; off = np.array([*d.map.origin, 0.]); moving = []
    for q in d.tracks:
        k = np.searchsorted(q.steps, i)
        if k >= len(q.steps) or q.steps[k] != i or np.hypot(*(q.states[k, :2] - ego)) > radius: continue
        s = q.states[k]; v = d._speeds(q); a = v[min(k + 1, len(v) - 1)] - v[max(k - 1, 0)]; a = a / max(d.dt * (min(k + 1, len(v) - 1) - max(k - 1, 0)), 1e-9); w = math.remainder(q.states[min(k + 1, len(v) - 1), 3] - q.states[max(k - 1, 0), 3], 2 * math.pi) / max(d.dt * (min(k + 1, len(v) - 1) - max(k - 1, 0)), 1e-9); l, b, h = q.size; lamps = int(s[8]); wheel = min(.35, h / 3); person = q.cls == "person"
        moving.append(P((1, id(WHO + q.id)), (2, P((1, P((1, l), (2, b), (3, h))), (2, _v3(s[0], s[1], s[2] + h / 2)), (3, _turn(math.remainder(s[3], 2 * math.pi), -s[4], s[5])), (4, _v3(*v[k])), (5, _v3(*a)), (6, _turn(w)))), (3, 3 if person else 2), (4, [id(LANE + int(s[10]))] if not person and int(s[10]) in d.map.lanes and not int(s[9]) & 2 else None),
            (5, None if person else P((2, wheel), (3, 2 if q.cls in ("bicycle", "motorcycle") else 4), (4, _v3(-l * .3, 0, wheel - h / 2)), (5, _v3(l * .3, 0, wheel - h / 2)))), (6, None if person else P((1, _VEHICLE.get(q.kind, _VEHICLE.get(q.cls, 4))), (2, P((1, 4 if lamps & LEFT_LAMP else 3 if lamps & RIGHT_LAMP else 2), (7, 3 if lamps & BRAKE_LAMP else 2))))), (7, q.kind)))
    lights = []; made = d.map.__dict__.setdefault("_osi_lights", {})
    for n, (k, l) in enumerate(d.map.lights.items()):
        p = np.array(l["point"]) - off; far = p[:2] - ego; c = d.color(k, i)
        if np.hypot(*(far - np.round(far / d.map.size) * d.map.size if d.map.repeats else far)) > radius: continue
        if (k, c) not in made: made[k, c] = [P((1, id(LIGHT + 3 * n + bulb)), (2, P((1, P((1, .2), (2, .2), (3, .2))), (2, _v3(p[0], p[1], p[2] + 2.9 - .3 * bulb)), (3, _turn(math.remainder(l["yaw"] + math.pi, 2 * math.pi))))), (3, P((1, 2 + bulb), (2, 2), (3, 3 if ("red", "yellow", "green")[bulb] == c else 2), (5, [id(LANE + w) for w in d.map.governs[k]])))) for bulb in range(3)]
        lights += made[k, c]
    return P((1, P((1, 3), (2, 8), (3, 0))), (2, P((1, int(t)), (2, round((t - int(t)) * 1e9)))), (3, id(WHO)), (5, moving), (7, lights), (13, 276)) + b"".join(P(q) for q in static)
def write_osi(d, path, static="first", radius=200.):
    """A trace: each message with its length before it (4 bytes, little-endian). `static`: whether lanes, lines and signs are in the "first" message only or in "every" one."""
    if static not in ("first", "every"): raise ValueError("static is 'first' or 'every'")
    world = osi_map(d)
    with open(path, "wb") as f:
        for i in range(len(d.times)): m = osi(d, i, world if i == 0 or static == "every" else (), radius); f.write(struct.pack("<I", len(m)) + m)
    return path

# ---- OpenLABEL
def write_openlabel(d, path, radius=100., lanes=True):
    """OpenLABEL 1.0: everybody within `radius` metres of the ego as boxes in every frame, what they do, events, the lanes around, and who is on which."""
    from .openlabel import Labels, quaternion_of
    o = Labels(d.name, comment=f"{d.scenario or 'traffic'}, {d.weather}, seed {d.seed}"); o.system("map", "scene_cs"); o.system("ego", "local_cs", "map"); o.context("weather", d.weather); me = d.tracks[0].states
    if d.scenario: o.context("scenario", str(d.scenario))
    if lanes:
        seen = {}
        for k in range(0, len(me), max(1, round(2 / d.dt))): seen.update({l["id"]: l for l in d.map.near(*me[k, :2], radius)["lanes"]})
        for k, l in seen.items(): o.object(f"lane {k}", "Lane", key=f"lane{k}", data=dict(poly3d=[dict(name="centre", val=np.round(l["points"], 3).reshape(-1).tolist(), closed=False, coordinate_system="map")], num=[dict(name="width", val=l["width"])]))
    for i, s in enumerate(me): o.frame(i, d.times[i]); o.pose(i, "map", "ego", s[:3], quaternion_of(s[3], s[4], s[5]))
    for t in d.tracks:
        ok = np.flatnonzero(np.hypot(*(t.states[:, :2] - me[t.steps, :2]).T) < radius)
        if not len(ok): continue
        key = f"t{t.id}"; o.object("ego" if t.slot == 0 else f"{t.kind} {t.id}", dict(person="Pedestrian", bicycle="Cyclist").get(t.cls, t.cls.capitalize()), key=key); v = d._speeds(t); on = {}
        for k in ok: s = t.states[k]; o.see(int(t.steps[k]), key, cuboid=[dict(name="box", coordinate_system="map", val=[*(round(float(x), 4) for x in (*s[:2], s[2] + t.size[2] / 2)), *(round(x, 6) for x in quaternion_of(s[3], s[4], s[5])), *(round(float(x), 3) for x in t.size)])], vec=[dict(name="velocity", coordinate_system="map", val=[round(float(x), 3) for x in v[k]])]); on.setdefault(int(s[10]), []).append(int(t.steps[k]))
        doing = "lying" if t.cls == "person" else "crashed"; down = [int(t.steps[k]) for k in ok if int(t.states[k, 9]) & (FALLEN if t.cls == "person" else WRECK)]; moving = [int(t.steps[k]) for k in ok if t.states[k, 6] > .3]
        if down: o.act(doing, key, down)
        if moving: o.act("walking" if t.cls == "person" else "moving", key, moving)
        if lanes and t.cls != "person": [o.relate("isOn", key, f"lane{w}", f) for w, f in on.items() if w in seen]
    for e in d.events: o.event(e["event"], round(e["time"] / d.dt), "t0")
    return o.save(path)

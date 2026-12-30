"""ASAM OpenSCENARIO XML (1.0 to 1.3), read and driven.

    s = streetloom.openscenario.load("cut_in.xosc")
    env = streetloom.make(map=s.map, scenario=s, vehicles=len(s.entities), pedestrians=8)       # the road network of the file; your car is its first vehicle, or ego="name"
    s.skipped                                                                                    # what the file asks for and this simulator does not do

Your car starts where the file says and is then yours to drive. With load(..., drive_ego=True) it does what the file says, too. To write a drive as OpenSCENARIO see streetloom.motion.
Understood: places in the world, on roads and lanes, and relative to others; speeds, lane changes, trajectories, routes, appearing and vanishing; conditions on time, distance, headway, time to collision, speed, place, distance driven and on
other parts of the storyboard. Trajectories are polylines. Whoever has a speed but no trajectory keeps to its lane and heeds nobody, as the standard asks."""
import bisect, math, os, re
import xml.etree.ElementTree as E
from collections import Counter
import numpy as np
from .scenario import _POSE

_KINDS = dict(car="sedan", van="van", truck="truck", semitrailer="truck", trailer="truck", bus="bus", motorbike="motorbike", bicycle="cyclist")

class Roads:
    """Reference lines and lanes of an OpenDRIVE file, for places given as road, lane and distance."""
    def __init__(self, path): self.roads = {r.get("id"): r for r in E.parse(path).getroot().findall("road")}; self._done = {}
    @staticmethod
    def _poly(rows, s, key="s"):
        n = None
        for r in rows:
            if float(r.get(key, 0)) <= s + 1e-9: n = r
        if n is None: return 0.
        d = s - float(n.get(key, 0)); return sum(float(n.get(k, 0)) * d ** i for i, k in enumerate("abcd"))
    def _line(self, road, s):
        g = [q for q in road.find("planView").findall("geometry")]; k = max(0, bisect.bisect_right([float(q.get("s")) for q in g], s) - 1); g = g[k]; f = lambda n, v=0.: float(g.get(n, v)); d = min(max(s - f("s"), 0.), f("length")); x, y, h, L = f("x"), f("y"), f("hdg"), f("length"); q = g[0]; v = lambda n, w=0.: float(q.get(n, w))
        if q.tag == "line": return x + d * math.cos(h), y + d * math.sin(h), h
        if q.tag in ("arc", "spiral"):
            a, b = (v("curvature"), v("curvature")) if q.tag == "arc" else (v("curvStart"), v("curvEnd")); n = max(2, int(d / .5) + 1); t = (np.arange(n) + .5) * d / n; w = h + a * t + (b - a) / max(L, 1e-9) * t * t / 2; return x + np.cos(w).sum() * d / n, y + np.sin(w).sum() * d / n, h + a * d + (b - a) / max(L, 1e-9) * d * d / 2
        U, V = (([v(c + n) for c in "abcd"] for n in "UV") if q.tag == "paramPoly3" else ([0, 1, 0, 0], [v(c) for c in "abcd"])); end = 1. if q.tag == "paramPoly3" and q.get("pRange") != "arcLength" else L; p = np.linspace(0, end, 400); der = lambda w, p: w[1] + 2 * w[2] * p + 3 * w[3] * p * p; r = np.hypot(der(U, p), der(V, p)); arc = np.r_[0, np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(p))]; t = float(np.interp(d * arc[-1] / max(L, 1e-9), arc, p)); at = lambda w: w[0] + w[1] * t + w[2] * t * t + w[3] * t ** 3; c, z = math.cos(h), math.sin(h); a = math.atan2(der(V, t), der(U, t)); return x + c * at(U) - z * at(V), y + z * at(U) + c * at(V), h + a
    def find(self, x, y):
        """The road nearest to a place, junctions last, and the distance along it."""
        if not self._done:
            at = [(k, s, *self._line(r, s)[:2], r.get("junction", "-1") != "-1") for k, r in self.roads.items() for s in np.arange(0, float(r.get("length")), 2.)]; self._done["who"], self._done["at"] = [q[:2] for q in at], np.array([q[2:] for q in at], float)
        a = self._done["at"]; return self._done["who"][int((np.hypot(a[:, 0] - x, a[:, 1] - y) + 5 * a[:, 2]).argmin())]
    def place(self, road, s, t=0., lane=None, offset=0.):
        """x, y and heading of the traffic on that lane."""
        if road not in self.roads: raise ValueError(f"the map has no road {road!r}")
        r = self.roads[road]; s = min(max(s, 0.), float(r.get("length"))); x, y, h = self._line(r, s); back = False
        if lane is not None:
            n = int(lane); L = r.find("lanes"); t = self._poly(L.findall("laneOffset"), s); sec = [q for q in L.findall("laneSection") if float(q.get("s")) <= s + 1e-9][-1]; side = {int(q.get("id")): q for w in ("left", "right") if sec.find(w) is not None for q in sec.find(w).findall("lane")}
            if n and n not in side: raise ValueError(f"road {road!r} has no lane {n} at {s:.1f} m")
            sg = 1 if n > 0 else -1
            for i in range(1, abs(n) + 1): w = self._poly(side[sg * i].findall("width"), s - float(sec.get("s")), "sOffset"); t += sg * w * (.5 if i == abs(n) else 1)
            back = n > 0 and r.get("rule") != "LHT" or n < 0 and r.get("rule") == "LHT"
        t += offset; return x - math.sin(h) * t, y + math.cos(h) * t, h + (math.pi if back else 0.)

class _Who:
    """Someone of the file, in one world."""
    def __init__(self, name, kind, cls): self.name, self.kind, self.cls = name, kind, cls; self.actor = self.path = self.ramp = self.side = self.v = self.last = None; self.driven = 0.; self.there = False      # path: a trajectory; ramp: a change of speed; side: a change of lane; v: the speed it keeps
class Scenario:
    """Call it with a world and it plays there: that is what `scenario=` of `streetloom.make` does."""
    def __init__(self, path, ego=None, drive_ego=False, parameters=None):
        self.path = os.path.abspath(path); root = E.parse(path).getroot(); head = root.find("FileHeader")
        if root.tag != "OpenSCENARIO" or root.find("Storyboard") is None: raise ValueError(f"{path} is no OpenSCENARIO file with a storyboard")
        self.version = (int(head.get("revMajor", 1)), int(head.get("revMinor", 0))); self.description = head.get("description", ""); self.skipped = Counter(); own = {q.get("name"): q.get("value") for q in root.findall("ParameterDeclarations/ParameterDeclaration")}; bad = set(parameters or {}) - set(own)
        if bad: raise ValueError(f"the scenario has no parameter {sorted(bad)[0]!r}; it has {sorted(own)}")
        self.parameters = {**own, **{k: str(v) for k, v in (parameters or {}).items()}}; self._fill(root, self.parameters); f = root.find("RoadNetwork/LogicFile"); self.map = os.path.normpath(os.path.join(os.path.dirname(self.path), f.get("filepath"))) if f is not None else None; self.roads = Roads(self.map) if self.map and os.path.exists(self.map) and self.map.lower().endswith(".xodr") else None; self.root = root; self.entities = {}
        for o in root.findall("Entities/ScenarioObject"):
            v = next((q for q in o if q.tag in ("Vehicle", "Pedestrian", "MiscObject", "CatalogReference", "ExternalObjectReference")), None); v = self._catalog(root, v) if v is not None and v.tag == "CatalogReference" else v
            if v is None or v.tag not in ("Vehicle", "Pedestrian"): self.skipped[f"object {o.get('name')}"] += 1; continue
            kind = next((p.get("value") for p in v.findall("Properties/Property") if p.get("name") == "type"), None); from .scenario import KINDS
            if v.tag == "Pedestrian": self.entities[o.get("name")] = ("person", "child" if kind == "child" or "child" in (v.get("name") or "").lower() else "adult")
            else: self.entities[o.get("name")] = ("car", kind if kind in KINDS else _KINDS.get(v.get("vehicleCategory"), "sedan"))
        cars = [n for n, (c, _) in self.entities.items() if c == "car"]; self.ego = ego or next((n for n in cars if n.lower() in ("ego", "hero", "egovehicle", "ego_vehicle")), cars[0] if cars else None); self.drive_ego = drive_ego; self.__name__ = os.path.splitext(os.path.basename(path))[0]; self.name = self.__name__
        if self.ego not in cars: raise ValueError(f"no vehicle {self.ego!r} in the scenario; there are {cars}")
        w = root.find(".//Init//Weather"); self.weather = None
        if w is not None:
            p = w.find("Precipitation"); wet = p is not None and p.get("precipitationType", "dry") != "dry" and float(p.get("precipitationIntensity", p.get("intensity", 0)) or 0) > 0; fog = w.find("Fog"); sun = w.find("Sun"); self.weather = "rain" if wet else "fog" if fog is not None and float(fog.get("visualRange", 1e5)) < 500 else "night" if sun is not None and float(sun.get("elevation", 1)) < 0 else "clear"
        self._begin = self._actions(root.find("Storyboard/Init/Actions")); self._acts = [(a, [e for e in a.iter("Event")]) for a in root.findall("Storyboard/Story/Act")]; self._end = root.find("Storyboard/StopTrigger")
    def __repr__(self): return f"<Scenario {self.name}: {len(self.entities)} participants, map {os.path.basename(self.map or '-')}{', skipped ' + ', '.join(self.skipped) if self.skipped else ''}>"
    @staticmethod
    def _fill(root, values):
        def one(m):
            n = m.group(1)
            if n not in values: raise ValueError(f"unknown parameter ${n}")
            return values[n]
        for e in root.iter():
            for k, v in e.attrib.items():
                if "${" in v: raise ValueError(f"expressions such as {v} are not supported")
                if v.startswith("$"): e.set(k, re.sub(r"\$(\w+)", one, v))
    def _catalog(self, root, ref):
        for d in root.findall("CatalogLocations/*/Directory"):
            folder = os.path.join(os.path.dirname(self.path), d.get("path"))
            for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
                if f.endswith(".xosc"):
                    c = E.parse(os.path.join(folder, f)).getroot().find("Catalog")
                    if c is not None and c.get("name") == ref.get("catalogName"):
                        for e in c:
                            if e.get("name") == ref.get("entryName"): self._fill(e, {**{p.get("name"): p.get("value") for p in e.iter("ParameterDeclaration")}, **{p.get("parameterRef"): p.get("value") for p in ref.iter("ParameterAssignment")}}); return e
        self.skipped[f"catalog {ref.get('catalogName')}"] += 1; n = (ref.get("entryName") or "").lower(); return E.Element("Pedestrian" if "ped" in n else "Vehicle", name=ref.get("entryName") or "", vehicleCategory=next((k for k in _KINDS if k in n), "car"))
    def _actions(self, init):
        out = []
        for e in init if init is not None else ():
            if e.tag == "Private": out += [((e.get("entityRef"),), a[0]) for a in e if len(a)]
            elif e.tag == "GlobalAction": out.append(((), e[0]))
        return sorted(out, key=lambda q: q[1].tag != "TeleportAction")
    # ---- playing
    def __call__(self, world, rng):
        play = _Play(self, world); world.story = self.name; return play
class _Play:
    def __init__(self, s, world):
        self.s, self.w = s, world; world.clear(); self.who = {n: _Who(n, k, c) for n, (c, k) in s.entities.items()}; self.state = {}; self.runs = Counter(); self.jobs = []; self.time = 0.; self.edge = {}; self.begun = set(); self.over = False
        me = self.who[s.ego]; me.actor, me.there = world.ego, True
        for names, a in s._begin: self.act(names, a)
        self.tick(); world.when(lambda w: True, self.tick, again=True)
    def skip(self, what): self.s.skipped[what] += 1
    def at(self, name): a = self.who[name].actor; o = self.w.origin; return a.x - o[0], a.y - o[1], a.yaw, a.speed
    def place(self, p, name=None):
        """x, y, heading of a Position; the heading is None where the file gives none."""
        q = p[0]; f = lambda n, v=0.: float(q.get(n, v)); turn = q.find("Orientation"); h = float(turn.get("h", 0)) if turn is not None else 0.; free = turn is not None and turn.get("type") == "absolute"
        if q.tag == "WorldPosition": return f("x"), f("y"), float(q.get("h")) if q.get("h") is not None else None
        if q.tag in ("LanePosition", "RoadPosition"):
            if not self.s.roads: raise ValueError(f"places on roads need the map {self.s.map}, an OpenDRIVE file")
            x, y, a = self.s.roads.place(q.get("roadId"), f("s"), f("t"), q.get("laneId"), f("offset")); return x, y, h if free else a + h
        if q.tag in ("RelativeWorldPosition", "RelativeObjectPosition"):
            x, y, a, _ = self.at(q.get("entityRef")); dx, dy = f("dx"), f("dy")
            if q.tag == "RelativeObjectPosition": dx, dy = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
            return x + dx, y + dy, h if free else a + h
        if q.tag == "RelativeLanePosition":
            k = self.beside(self.lane(*self.at(q.get("entityRef"))[:3]), int(q.get("dLane"))); x, y, _, _ = self.at(q.get("entityRef")); x, y, a, _ = self.along(k, x, y, f("ds", q.get("dsLane", 0))); o = f("offset"); return x - o * math.sin(a), y + o * math.cos(a), h if free else a + h
        raise ValueError(f"{q.tag} is not supported")
    def beside(self, k, n):
        """The lane `n` lanes to the left (negative: right) of lane `k`."""
        for _ in range(abs(n)):
            b = self.w.env.map.lanes[k]["left" if n > 0 else "right"]
            if not b: raise ValueError(f"there are no {abs(n)} lanes on that side")
            k = b["lane"]
        return k
    def line(self, k): return self.w.env.map.lanes[k]["points"][:, :2] - np.array(self.w.env.map.origin)
    @staticmethod
    def foot(p, x, y):
        """Nearest place on a line: how far off it is, the piece and the metres along that piece."""
        d = np.diff(p, axis=0); L = np.maximum(np.hypot(*d.T), 1e-9); t = np.clip(((np.array([x, y]) - p[:-1]) * d).sum(1) / L, 0, L); e = np.hypot(*(p[:-1] + d * (t / L)[:, None] - (x, y)).T); i = int(e.argmin()); return float(e[i]), i, float(t[i])
    def along(self, k, x, y, d=0.):
        """From the place on lane `k` nearest to x, y, `d` metres on: x, y, heading and lane."""
        m = self.w.env.map; p = self.line(k); _, i, t = self.foot(p, x, y); t += d
        while True:
            e = p[i + 1] - p[i]; L = float(np.hypot(*e))
            if t > L:
                if i + 2 < len(p): i += 1; t -= L; continue
                if m.lanes[k]["next"]: k = m.lanes[k]["next"][0]; p = self.line(k); i = 0; t -= L; continue
            elif t < 0:
                if i: i -= 1; t += float(np.hypot(*(p[i + 1] - p[i]))); continue
                if m.lanes[k]["prev"]: k = m.lanes[k]["prev"][0]; p = self.line(k); i = len(p) - 2; t += float(np.hypot(*(p[i + 1] - p[i]))); continue
            u = p[i] + e / max(L, 1e-9) * t; return float(u[0]), float(u[1]), math.atan2(e[1], e[0]), k
    def lane(self, x, y, a=None):
        """The nearest lane, one that leads along `a` if there is one."""
        best = None
        for l in self.w.env.map.near(x, y, 12)["lanes"]:
            p = self.line(l["id"]); e, i, _ = self.foot(p, x, y); d = p[i + 1] - p[i]; c = e + (0 if a is None else 5 * (1 - math.cos(math.atan2(d[1], d[0]) - a)))
            if best is None or c < best[0]: best = c, l["id"]
        if best is None: raise ValueError(f"no lane near {x:.1f}, {y:.1f}")
        return best[1]
    def put(self, w, x, y, yaw, v):
        o = self.w.origin; X, Y = x + o[0], y + o[1]
        if yaw is None: yaw = self.along(self.lane(x, y), x, y)[2]
        if w.name == self.s.ego: w.actor.place(X, Y, yaw, v)
        elif w.cls == "person": w.actor = w.actor or self.w.person((X, Y), who=w.kind); self.w.env.order(self.w.index, _POSE, w.actor.number, X, Y, yaw, v)
        else:
            if w.actor is None: w.actor = self._car(X, Y, w.kind)
            w.actor.put(X, Y, yaw, v)
        w.there = True; self.w._stale = True
    def _car(self, X, Y, kind):
        try: return self.w.car(at=(X, Y), kind=kind)
        except Exception:                                      # not on a lane: take a free place in the list and put it there
            from .scenario import Car, KINDS
            used = {q.actor.number for q in self.who.values() if q.actor is not None and q.cls == "car"}; n = next((i for i in range(1, 1 + self.w.env._cars) if i not in used and not self.w.actors[i, 0]), None)
            if n is None: raise RuntimeError(f"make the simulator with more vehicles: the scenario has {sum(c == 'car' for c, _ in self.s.entities.values())}") from None
            self.w.env.order(self.w.index, _POSE, n, X, Y, 0., 0., *[math.nan] * 3, KINDS.index(kind)); return Car(self.w, n)
    def mine(self, w): """Whether the file leads it, not you."""; return w.name != self.s.ego or self.s.drive_ego or self.time <= 0
    def cruise(self, w, v):
        """Keeps its lane at this speed and heeds nobody."""
        if w.cls == "person": w.actor.walk(max(v, 0.)); return
        w.actor.set_speed(v)
        if w.name == self.s.ego: return
        if int(w.actor.state) & 2: self._onto(w, w.actor.x, w.actor.y, v)
        w.actor.tune(max_speed=v, braking=9., ignore_lights=1., ignore_signs=1., ignore_cars=1., ignore_people=1., change_lanes=0., briskness=3.)
    def slide(self, w, k, offset, T, far, soft):
        """Over to lane `k` within `T` seconds, or within `far` metres if given."""
        x, y, a, _ = self.at(w.name); X, Y, A, k = self.along(k, x, y); off = (y - Y) * math.cos(A) - (x - X) * math.sin(A); w.side = dict(lane=k, x=X, y=Y, off=off, to=offset, T=max(T, 0.), far=far, soft=soft, f=0.)
    def sliding(self, w, v):
        q, dt = w.side, self.w.env.dt; at = lambda f: q["off"] + (q["to"] - q["off"]) * (f * f * (3 - 2 * f) if q["soft"] else f); o = at(q["f"]); a = self.along(q["lane"], q["x"], q["y"])[2]; x, y = q["x"] - o * math.sin(a), q["y"] + o * math.cos(a)
        if q["f"] >= 1 or not q["far"] and q["T"] <= 0:
            o = q["to"]; w.side = None; self.put(w, q["x"] - o * math.sin(a), q["y"] + o * math.cos(a), a, v)
            if w.name != self.s.ego: self.cruise(w, v); w.actor.tune(offset=o)
            return
        q["f"] = min(q["f"] + (v * dt / q["far"] if q["far"] else dt / q["T"]), 1.); side = at(q["f"]) - o; self.put(w, x, y, a + (math.atan2(side, v * dt) if v > .5 else 0.), v); q["x"], q["y"], _, q["lane"] = self.along(q["lane"], q["x"], q["y"], math.sqrt(max((v * dt) ** 2 - side ** 2, 0.)))
    def _onto(self, w, X, Y, v):
        """From a free place back onto the lane beneath, the same way round."""
        from .scenario import _PLACE, _LOOK, KINDS
        yaw, look = w.actor.yaw, w.actor.extra
        try: self.w.env.order(self.w.index, _PLACE, w.actor.number, X, Y, v, KINDS.index(w.kind), yaw); self.w.env.order(self.w.index, _LOOK, w.actor.number, look); self.w._stale = True
        except Exception: pass                                 # no lane there: it goes straight on
    def act(self, names, a):
        t = a.tag; mine = [self.who[n] for n in names if n in self.who]; free = lambda w: not self.mine(w)
        if t == "TeleportAction":
            for w in mine:
                if not free(w): x, y, h = self.place(a.find("Position"), w.name); self.put(w, x, y, h, w.actor.speed if w.there and w.actor else 0.)
        elif t == "LongitudinalAction" and a.find("SpeedAction") is not None:
            q = a.find("SpeedAction"); d = q.find("SpeedActionDynamics"); goal = q.find("SpeedActionTarget")[0]
            for w in mine:
                if free(w) or not w.there: continue
                w.path = None; v0 = w.actor.speed
                if goal.tag == "AbsoluteTargetSpeed": v = float(goal.get("value"))
                else: v = self.at(goal.get("entityRef"))[3]; v = v * float(goal.get("value")) if goal.get("speedTargetValueType") == "factor" else v + float(goal.get("value"))
                n = float(d.get("value", 0)); how = d.get("dynamicsDimension", "time"); T = 0. if d.get("dynamicsShape") == "step" else n if how == "time" else abs(v - v0) / max(n, 1e-6) if how == "rate" else 2 * n / max(v + v0, .1)
                if T <= 0:
                    w.ramp, w.v = None, v
                    if not w.side: self.cruise(w, v)
                else: w.ramp = (self.time, T, v0, v, d.get("dynamicsShape") in ("cubic", "sinusoidal"))
        elif t == "LateralAction" and a[0].tag in ("LaneChangeAction", "LaneOffsetAction"):
            q = a[0]
            for w in mine:
                if free(w) or w.cls == "person" or not w.there: continue
                x, y, h, v = self.at(w.name)
                try:
                    if q.tag == "LaneChangeAction":
                        goal = q.find("LaneChangeTarget")[0]; d = q.find("LaneChangeActionDynamics"); o = float(q.get("targetLaneOffset", 0) or 0)
                        if goal.tag == "RelativeTargetLane": other = goal.get("entityRef"); X, Y, H, _ = self.at(other); k = self.beside(self.lane(X, Y, H), int(goal.get("value"))); X, Y, A, _ = self.along(k, X, Y, (x - X) * math.cos(H) + (y - Y) * math.sin(H)); k = self.lane(X, Y, A)
                        elif self.s.roads: road, s = self.s.roads.find(x, y); X, Y, A = self.s.roads.place(road, s, lane=goal.get("value")); k = self.lane(X, Y, A)
                        else: raise ValueError("a lane number needs an OpenDRIVE map")
                        n = float(d.get("value", 0)); how = d.get("dynamicsDimension", "time"); T = 0. if d.get("dynamicsShape") == "step" else n if how == "time" else 3.5 / max(n, .1); self.slide(w, k, o, T, n if how == "distance" else 0., d.get("dynamicsShape") in ("cubic", "sinusoidal"))
                    else:
                        goal = q.find("LaneOffsetTarget")[0]; d = q.find("LaneOffsetActionDynamics"); o = float(goal.get("value")); k = self.lane(x, y, h)
                        if goal.tag != "AbsoluteTargetLaneOffset": self.skip("offset relative to another vehicle"); continue
                        self.slide(w, k, o, 0. if d.get("dynamicsShape") == "step" else math.sqrt(6 * abs(o) / float(d.get("maxLateralAcc", 1) or 1)), 0., True)
                except ValueError as why: self.skip(f"lane change of {w.name}: {why}"); continue
                w.path = None; w.v = v if w.v is None else w.v
        elif t == "RoutingAction":
            q = a[0]
            for w in mine:
                if free(w): continue
                if q.tag == "FollowTrajectoryAction":
                    line = q.find(".//Polyline"); base = q.find(".//Timing")
                    if line is None: self.skip("trajectory that is no polyline"); continue
                    if q.find(".//CatalogReference") is not None: self.skip("trajectory from a catalog"); continue
                    p = [self.place(v.find("Position")) for v in line.findall("Vertex")]; t_ = np.array([float(v.get("time", 0)) for v in line.findall("Vertex")]); xy = np.array([r[:2] for r in p], float)
                    if base is None or (np.diff(t_) <= 0).all(): far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; t_ = self.time + far / max(w.actor.speed if w.there else 1., .1)       # no times: at the speed it has
                    else: t_ = t_ * float(base.get("scale", 1)) + float(base.get("offset", 0)) + (self.time if base.get("domainAbsoluteRelative") == "relative" else 0.)
                    if all(r[2] is not None for r in p): h = np.unwrap([r[2] for r in p])
                    else: d = np.gradient(xy, axis=0) if len(xy) > 1 else np.zeros((1, 2)); h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
                    w.path = (t_, xy, h); w.ramp = w.side = w.v = None
                elif q.tag in ("AssignRouteAction", "AcquirePositionAction"):
                    e = q.findall(".//Position"); o = self.w.origin; x, y, _ = self.place(e[-1]); w.actor.drive_to(x + o[0], y + o[1])
                else: self.skip(q.tag)
        elif t == "EntityAction":
            w = self.who.get(a.get("entityRef"))
            if w is None: return
            if a.find("AddEntityAction") is not None: x, y, h = self.place(a.find("AddEntityAction/Position")); self.put(w, x, y, h, 0.)
            elif w.there and w.name != self.s.ego: w.actor.hide(); w.there = False; w.path = w.ramp = w.side = None
        elif t in ("EnvironmentAction", "ControllerAction", "VisibilityAction", "SynchronizeAction", "InfrastructureAction", "ParameterAction", "VariableAction"): self.skip(t) if t not in ("EnvironmentAction", "ControllerAction") else None
        else: self.skip(f"{t}/{a[0].tag}" if len(a) else t)
    # ---- conditions
    def holds(self, trigger):
        if trigger is None: return False
        return any(all([self.one(c) for c in g.findall("Condition")]) for g in trigger.findall("ConditionGroup"))
    def one(self, c):
        now = self.test(c); was = self.edge.get(c); self.edge[c] = now; e = c.get("conditionEdge", "none"); now = now if e == "none" else was is not None and (now and not was if e == "rising" else was and not now if e == "falling" else now != was); d = float(c.get("delay", 0) or 0)
        if d <= 0: return bool(now)
        if now: self.edge.setdefault((c, "at"), self.time)
        return (c, "at") in self.edge and self.time >= self.edge[c, "at"] + d
    def test(self, c):
        rule = lambda a, q: dict(greaterThan=a > float(q.get("value")), lessThan=a < float(q.get("value")), equalTo=abs(a - float(q.get("value"))) < 1e-3, greaterOrEqual=a >= float(q.get("value")) - 1e-9, lessOrEqual=a <= float(q.get("value")), notEqualTo=abs(a - float(q.get("value"))) >= 1e-3)[q.get("rule")]; v = c.find("ByValueCondition")
        if v is not None:
            q = v[0]
            if q.tag == "SimulationTimeCondition": return rule(self.time, q)
            if q.tag == "ParameterCondition": return self.s.parameters.get(q.get("parameterRef")) == q.get("value")
            if q.tag == "StoryboardElementStateCondition": s = q.get("state"); have = self.state.get(q.get("storyboardElementRef").split("::")[-1], ""); return dict(startTransition="run", runningState="run", completeState="end", endTransition="end", stopTransition="end", standbyState="").get(s) == have if s != "startTransition" else have in ("run", "end")
            self.skip(q.tag); return False
        e = c.find("ByEntityCondition"); who = [r.get("entityRef") for r in e.iter("EntityRef")]; every = e.find("TriggeringEntities").get("triggeringEntitiesRule") == "all"; q = e.find("EntityCondition")[0]; out = []
        for n in who:
            if n not in self.who or not self.who[n].there: out.append(False); continue
            x, y, a, s = self.at(n); L = self.who[n].actor.length
            def gap(other):
                X, Y, A, S = self.at(other); d = np.array([X - x, Y - y]); along = d @ [math.cos(a), math.sin(a)]; off = abs(d @ [-math.sin(a), math.cos(a)]); l = (L + self.who[other].actor.length) / 2 if q.get("freespace") == "true" else 0.; return max(along - l, 0.) if along > 0 else min(along + l, 0.), off, S * math.cos(A - a), max(np.hypot(*d) - l, 0.)
            if q.tag == "RelativeDistanceCondition": g = gap(q.get("entityRef")); kind = q.get("relativeDistanceType"); out.append(rule(g[1] if kind == "lateral" else abs(g[0]) if kind == "longitudinal" else g[3], q))
            elif q.tag == "TimeHeadwayCondition": g = gap(q.get("entityRef")); out.append(g[0] >= 0 and s > .01 and rule(g[0] / s, q))
            elif q.tag == "TimeToCollisionCondition":
                o = q.find("TimeToCollisionConditionTarget/EntityRef")
                if o is None: X, Y, _ = self.place(q.find("TimeToCollisionConditionTarget/Position")); far, closing = math.hypot(X - x, Y - y), s
                else: g = gap(o.get("entityRef")); far, closing = abs(g[0]), (s - g[2]) * (1 if g[0] >= 0 else -1)
                out.append(closing > .01 and rule(far / closing, q))
            elif q.tag == "SpeedCondition": out.append(rule(s, q))
            elif q.tag == "RelativeSpeedCondition": out.append(rule(s - self.at(q.get("entityRef"))[3], q))
            elif q.tag == "ReachPositionCondition": X, Y, _ = self.place(q.find("Position")); out.append(math.hypot(X - x, Y - y) <= float(q.get("tolerance")))
            elif q.tag == "DistanceCondition": X, Y, _ = self.place(q.find("Position")); out.append(rule(math.hypot(X - x, Y - y), q))
            elif q.tag == "TraveledDistanceCondition": out.append(self.who[n].driven >= float(q.get("value")))
            elif q.tag == "StandStillCondition": out.append(self.edge.setdefault((c, n), self.time) + float(q.get("duration")) <= self.time if s < .01 else bool(self.edge.pop((c, n), None)) and False)
            else: self.skip(q.tag); out.append(False)
        return bool(out) and (all(out) if every else any(out))
    def tick(self):
        """Before every step."""
        self.w._stale = True; self.time = round(self.w.seconds, 9); dt = self.w.env.dt
        for w in self.who.values():
            if w.there and w.actor is not None:
                p = self.at(w.name)[:2]
                if w.last: d = np.subtract(p, w.last); w.driven += float(np.hypot(*(d - np.round(d / self.w.size) * self.w.size)))
                w.last = p
        if not self.over and self.holds(self.s._end): self.over = True
        if not self.over:
            for act, events in self.s._acts:
                if act not in self.begun:
                    if act.find("StartTrigger") is not None and not self.holds(act.find("StartTrigger")): continue
                    self.begun.add(act); self.state[act.get("name")] = "run"
                if self.state.get(act.get("name")) == "end" or act.find("StopTrigger") is not None and self.holds(act.find("StopTrigger")): self.state[act.get("name")] = "end"; continue
                for g in act.findall("ManeuverGroup"):
                    actors = [r.get("entityRef") for r in g.findall("Actors/EntityRef")]
                    for e in g.iter("Event"):
                        if self.runs[e] >= int(e.get("maximumExecutionCount", 1)): continue
                        if e.find("StartTrigger") is None or self.holds(e.find("StartTrigger")):
                            self.runs[e] += 1; self.state[e.get("name")] = "run"
                            for a in e.findall("Action"): self.act(actors, a[0][0]); self.state[a.get("name")] = "run"
                            self.jobs.append((e, actors))
            for e, actors in list(self.jobs):
                if not any(self.who[n].ramp or self.who[n].side or self.who[n].path for n in actors if n in self.who):
                    self.state[e.get("name")] = "end"; [self.state.__setitem__(a.get("name"), "end") for a in e.findall("Action")]; self.jobs.remove((e, actors))
        for w in self.who.values():
            if not w.there or not self.mine(w): continue
            if w.ramp:
                at, T, v0, v1, soft = w.ramp; f = min((self.time - at + dt) / T, 1.); w.v = v0 + (v1 - v0) * (f * f * (3 - 2 * f) if soft else f); w.ramp = None if f >= 1 else w.ramp
                if not w.side: self.cruise(w, w.v)
            elif w.v is not None and not w.side and w.name == self.s.ego: w.actor.set_speed(w.v)
            if w.side: self.sliding(w, w.v)
            if w.path:
                t, xy, h = w.path; a, b = self.time, self.time + dt
                if a < t[0] - 1e-6: continue
                if a > t[-1] - 1e-6: v = w.actor.speed if w.there else 0.; self.put(w, *xy[-1], h[-1], 0. if self.over or w.cls == "person" else v); w.path = None; continue
                at = lambda s: np.array([np.interp(s, t, xy[:, 0]), np.interp(s, t, xy[:, 1])]); p, q = at(a), at(b); d = q - p; yaw = float(np.interp(a, t, h)); v = float(np.hypot(*d)) / dt; self.put(w, *p, yaw, v if d @ [math.cos(yaw), math.sin(yaw)] >= 0 else 0.)
def load(path, ego=None, drive_ego=False, parameters=None):
    """A scenario from an .xosc file. `ego`: the name of your car. `drive_ego`: it does what the file says instead of listening to actions. `parameters`: values for those that the file declares."""
    return Scenario(path, ego, drive_ego, parameters)

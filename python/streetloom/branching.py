"""One moment, many futures: keep the present of a world, put it back later, or continue it in several ways.

    now = env.save()                                     # everything in world 0: traffic, lights, weather, triggers of the scenario
    ...
    obs = env.restore(now)                               # as if nothing had happened since
    obs = env.branch(0)                                  # every world continues from the present of world 0

    for o in env.what_if({"brake": (-1, 0), "left": (0, .3), "policy": policy, "as usual": None}, seconds=4): print(o)

A restored world repeats itself exactly, in numbers and pictures. Worlds that continue from the same moment with the same actions stay exactly the same in all numbers; their pictures may differ in a few of a thousand pixels,
at edges, and LiDAR points by hundredths of a millimetre, because each world is computed in a place of its own. `what_if` leaves the simulator as it found it.
"""
import copy, functools, types
from dataclasses import dataclass, field
import numpy as np
from .scenario import Actor, World

EVENTS = ("hit_vehicle", "hit_person", "hit_static", "off_road", "red_light", "off_route", "trip_end"); HITS = 7; ENDS = 7 | 8 | 32
_PLAIN = (type(None), bool, int, float, complex, str, bytes, type, types.ModuleType, types.BuiltinFunctionType, np.generic)

def _carry(x, memo):
    """A copy of what a scenario remembers, in which one world stands for another. Functions are copied with the variables they enclose; the simulator itself is not."""
    if isinstance(x, _PLAIN) or isinstance(x, _Simulator): return x
    if id(x) in memo: return memo[id(x)][0]
    def note(new): memo[id(x)] = new, x; return new      # x is kept too, so that its id stays its own
    go = lambda v: _carry(v, memo)
    if isinstance(x, World): return x
    if isinstance(x, Actor): new = note(object.__new__(type(x))); new.__dict__.update({k: go(v) for k, v in x.__dict__.items()}); return new
    if isinstance(x, (np.ndarray, np.random.Generator)): return note(copy.deepcopy(x))
    if type(x) in (list, set): new = note(type(x)()); (new.extend if type(x) is list else new.update)([go(v) for v in x]); return new
    if type(x) is dict: new = note({}); new.update({go(k): go(v) for k, v in x.items()}); return new
    if type(x) is tuple: return note(tuple(go(v) for v in x))
    if isinstance(x, types.FunctionType):
        if not x.__closure__ and not x.__defaults__ and not x.__kwdefaults__: return x
        cells = tuple(memo[id(c)][0] if id(c) in memo else memo.setdefault(id(c), (types.CellType(), c))[0] for c in x.__closure__ or ()); new = note(types.FunctionType(x.__code__, x.__globals__, x.__name__, None, cells))
        new.__dict__.update(x.__dict__); new.__defaults__ = go(x.__defaults__); new.__kwdefaults__ = go(x.__kwdefaults__)
        for old, c in zip(x.__closure__ or (), cells):
            if (id(c), "filled") not in memo:
                memo[id(c), "filled"] = True
                try: c.cell_contents = go(old.cell_contents)
                except ValueError: pass      # a variable that has no value yet
        return new
    if isinstance(x, types.MethodType): return note(types.MethodType(x.__func__, go(x.__self__)))
    if isinstance(x, functools.partial): return note(functools.partial(go(x.func), *map(go, x.args), **{k: go(v) for k, v in x.keywords.items()}))
    if type(x).__module__.partition(".")[0] == "torch" or not hasattr(x, "__dict__"):
        try: return note(copy.deepcopy(x))
        except Exception: return note(x)      # what cannot be copied, such as an open file, is shared
    try: new = copy.copy(x)
    except Exception: return note(x)
    note(new)
    for k, v in list(vars(x).items()):
        try: object.__setattr__(new, k, go(v))
        except (AttributeError, TypeError): pass
    return new

def _outside(f, memo):
    """What a scenario function refers to outside itself, such as a list that collects results: shared by all worlds, so it is not copied."""
    if id(f) in memo: return memo
    memo[id(f)] = f, f
    if type(f) in (list, tuple): [_outside(v, memo) for v in f]
    for c in getattr(f, "__closure__", None) or ():
        memo[id(c)] = c, c; memo[id(c), "filled"] = True
        try: _outside(c.cell_contents, memo)
        except ValueError: pass
    return memo

class Moment:
    """What `save` returns. It belongs to the simulator that made it and takes about 50 kB of memory until nobody refers to it any more."""
    def __init__(self, env, number, world): self.env, self._number, self.world, self.steps = env, number, world, int(env.steps[world]); self._seed = self._episode = None; self._story = None; self._triggers = []; self._stand = None
    def __repr__(self): return f"Moment(world {self.world}, {self.steps * self.env.dt:.2f} s after its start)"
    def __del__(self):
        try: self.env._drop(self._number)
        except Exception: pass      # the simulator is closed already

def _gaps(ax, ay, ah, al, aw, bx, by, bh, bl, bw):
    """Metres between rectangles (centre, heading, length, width); 0 where they touch."""
    def out(px, py, ph, pl, pw, qx, qy, qh, ql, qw):
        c, s, d, e = np.cos(ph), np.sin(ph), np.cos(qh), np.sin(qh); best = np.inf
        for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            x, y = px + i * pl / 2 * c - j * pw / 2 * s - qx, py + i * pl / 2 * s + j * pw / 2 * c - qy
            best = np.minimum(best, np.hypot(np.maximum(np.abs(x * d + y * e) - ql / 2, 0), np.maximum(np.abs(y * d - x * e) - qw / 2, 0)))
        return best
    a, b = (ax, ay, ah, al, aw), (bx, by, bh, bl, bw); return np.minimum(out(*a, *b), out(*b, *a))
OWN = 4.6, 1.9      # the car itself, near enough for distances
def closest(objects):
    """Metres from the car to the nearest vehicle or person, for each world, from `objects` as in the observations."""
    o = objects; g = _gaps(0., 0., 0., *OWN, o[..., 1], o[..., 2], o[..., 3], o[..., 5], o[..., 6]); return np.where(o[..., 0] > 0, g, np.inf).min(-1)

@dataclass
class Outcome:
    """How one option went. `events`: seconds after the moment at which each first happened, of EVENTS. `ended`: the event that ended it, or None. `seconds`: how long it lasted. `metres`: how far along the route.
    `closest`: metres to the nearest vehicle or person at the tightest point. `path`: x, y, yaw and speed after every step. `pictures`: those of the first camera, if asked for."""
    name: str
    crashed: bool = False
    ended: str = None
    seconds: float = 0.
    metres: float = 0.
    closest: float = np.inf
    events: dict = field(default_factory=dict)
    path: np.ndarray = None
    pictures: list = field(default_factory=list, repr=False)
    def __repr__(self): return f"{self.name}: {self.ended or 'fine'} after {self.seconds:.2f} s, {self.metres:.1f} m driven, nearest {self.closest:.1f} m"
    def numbers(self): return dict(name=self.name, crashed=self.crashed, ended=self.ended, seconds=round(self.seconds, 2), metres=round(self.metres, 1), closest=round(self.closest, 2) if np.isfinite(self.closest) else None, events={k: round(v, 2) for k, v in self.events.items()})

def _numpy(a): return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
def _one(obs, w): return {k: [x[w:w + 1] for x in v] if isinstance(v, (list, tuple)) else v[w:w + 1] for k, v in obs.items()}
def _options(options, steps):
    named = options.items() if hasattr(options, "items") else ((getattr(o, "__name__", None) if callable(o) else None if o is None else str(o), o) for o in options); out = []
    for i, (n, o) in enumerate(named):
        if o is not None and not callable(o):
            o = np.asarray(_numpy(o), np.float32)
            if o.shape != (2,) and (o.ndim != 2 or o.shape[1] != 2 or not len(o)): raise ValueError(f"option {n!r}: give None, a function, (throttle, steering) or one such pair for each step")
            o = np.broadcast_to(o, (steps, 2)) if o.ndim == 1 else np.concatenate([o[:steps], np.repeat(o[-1:], max(steps - len(o), 0), 0)])
        out.append((str(n) if n is not None else "as usual" if o is None else f"option {i}", o))
    if not out: raise ValueError("there is nothing to compare: give at least one option")
    return out

class _Simulator: """What both kinds of simulator, here and remote, are."""

class Branching(_Simulator):
    def save(self, world=0):
        """Keeps the present of a world for `restore`: cars, people, lights, weather, and what a scenario has planned."""
        if not 0 <= world < self.worlds: raise IndexError(f"there are {self.worlds} worlds")
        m = Moment(self, self._keep(int(world)), int(world)); own = self._worlds.get(world)
        if hasattr(self, "_seeds"): m._seed, m._episode = self._seeds[world], int(self.episode[world])
        if own is not None and (own._triggers or own.story is not None): m._stand = World(self, world); m._story = own.story; m._triggers = _carry(own._triggers, _outside(getattr(self, "scenario", None), {}) | {id(own): (m._stand, own), id(own.ego): (m._stand.ego, own.ego)})
        return m
    def _return(self, moment, worlds):
        if not isinstance(moment, Moment) or moment.env is not self: raise ValueError("this moment belongs to another simulator")
        for w in worlds:
            if not 0 <= w < self.worlds: raise IndexError(f"there are {self.worlds} worlds")
            self._put_back(moment._number, w); self.steps[w] = moment.steps
            if w == moment.world and moment._seed is not None: self._seeds[w], self.episode[w] = moment._seed, moment._episode
            if moment._stand is not None or w in self._worlds:
                own = self.world(w); own._begin(); own.story = moment._story
                if moment._stand is not None: own._triggers = _carry(moment._triggers, _outside(getattr(self, "scenario", None), {}) | {id(moment._stand): (own, moment._stand), id(moment._stand.ego): (own.ego, moment._stand.ego)})
    def restore(self, moment, worlds=None, images=True):
        """Puts a moment back, into the world it came from or into those listed, and returns the observations. Worlds that later start again do so with their own seeds."""
        self._ready_to_change(); self._return(moment, [moment.world] if worlds is None else [int(w) for w in np.atleast_1d(worlds)]); return self._look(images)
    def branch(self, world=0, into=None, images=True):
        """Continues the present of `world` in all worlds, or in those listed in `into`, and returns the observations."""
        m = self.save(world); return self.restore(m, [w for w in range(self.worlds) if w != world] if into is None else into, images)
    def what_if(self, options, seconds=3., world=0, images=False):
        """Tries each option from the present of `world` and returns an `Outcome` for each; afterwards everything is as before. `options`: a dict of names, or a list. An option is None (the built-in driver), (throttle, steering) to hold,
        an array of one such pair for each step (the last one is held), or a function as policy(obs), which gets the observations of its world alone, as if there were only one.
        As many options run at once as there are worlds. `images`: keep the pictures of the first camera; functions then see pictures too."""
        steps = max(round(seconds / self.dt), 1); options = _options(options, steps)
        if not 0 <= world < self.worlds: raise IndexError(f"there are {self.worlds} worlds")
        if images and "rgb" not in self._views: raise ValueError("images need a camera and the output 'rgb'")
        self._ready_to_change(); tape, self._tape = self._tape, None; painter = self._painter; past = dict(painter._past) if painter else None; before = [self.save(w) for w in range(self.worlds)]; out = []
        try:
            for at in range(0, len(options), self.worlds): out += self._futures(options[at:at + self.worlds], before[world], steps, images)
        finally:
            self._ready_to_change()
            for w, m in enumerate(before): self._return(m, [w])
            self._look(images); self._tape = tape
            if painter: painter._past = past
        return out
    def _futures(self, options, start, steps, images):
        n = len(options); starts = start if isinstance(start, list) else [start] * n; [self._return(m, [w]) for w, m in enumerate(starts)]; out = [Outcome(name) for name, _ in options]; live = np.ones(n, bool); paths = [[] for _ in options]; asks = [i for i, (_, o) in enumerate(options) if callable(o)]
        obs = self._look(images) if images or asks else None; flat = lambda o: _numpy(o["rgb"][0][:n] if isinstance(o["rgb"], list) else o["rgb"][:n, 0]).copy()
        if images: [o.pictures.append(p) for o, p in zip(out, flat(obs))]
        for t in range(steps):
            a = np.full((self.worlds, 2), np.nan, np.float32)
            for i, (_, o) in enumerate(options):
                if o is not None and live[i]: a[i] = _numpy(o(_one(obs, i))).reshape(-1)[:2] if callable(o) else o[t]
            f, ego, _, _, _ = self._advance(a); near = closest(self._objects[:n]); obs = self._look(images) if images or asks else None; shots = flat(obs) if images else None
            for i in np.flatnonzero(live):
                o = out[i]; o.seconds = (t + 1) * self.dt; o.metres += float(ego[i, 11]); o.closest = min(o.closest, float(near[i])); paths[i].append(ego[i, :4]); flags = int(f[i])
                for k, e in enumerate(EVENTS):
                    if flags >> k & 1: o.events.setdefault(e, o.seconds)
                if images: o.pictures.append(shots[i])
                if flags & (ENDS | 64): o.crashed = bool(flags & HITS); o.ended = next(e for k, e in enumerate(EVENTS) if flags & (ENDS | 64) & 1 << k); live[i] = False
            if not live.any(): break
        for o, p in zip(out, paths): o.path = np.array(p, np.float32)
        return out

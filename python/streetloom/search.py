"""Finds the situations in which a driver crashes.

    from streetloom.search import search
    report = search(policy, tries=1000)                  # policy(obs) -> (worlds, 2) as for env.step; None: the built-in driver
    print(report)
    report.video("worst.mp4", report.failures[0], policy)
    report.save("report.json")

A scenario draws its numbers (distances, speeds, moments) at random. The search looks at how close each try came to a crash, changes the numbers of the closest ones a little and tries again, so it
gets to rare crashes sooner than chance does. It works with every scenario, also your own. Each failure holds what it takes to happen again: scenario, seed, weather and drawn numbers.
Then each failure is driven once more, and from moments ever longer before the crash simple ways out are tried: braking, swerving, both. `avoidable` says how late one of them still worked.
"""
import json, math, statistics
from dataclasses import asdict, dataclass, field
import numpy as np
from . import WEATHER, make
from .branching import EVENTS, HITS, OWN, _gaps, _numpy, _one

DICE = 24      # numbers of a scenario that the search can change; it draws further ones at random
class Dice:
    """Stands in for numpy's random generator in a scenario: the first numbers drawn come from a list between 0 and 1."""
    def __init__(self, numbers, seed): self.numbers, self.at, self._more = [float(x) for x in numbers], 0, np.random.default_rng(seed)
    def _next(self): self.at += 1; return self.numbers[self.at - 1] if self.at <= len(self.numbers) else float(self._more.random())
    def _many(self, size, f): return f(self._next()) if size is None else np.array([f(self._next()) for _ in range(int(np.prod(size)))]).reshape(size)
    def random(self, size=None): return self._many(size, float)
    def uniform(self, low=0., high=1., size=None): return self._many(size, lambda u: low + (high - low) * u)
    def integers(self, low, high=None, size=None, endpoint=False):
        if high is None: low, high = 0, low
        n = int(high) - int(low) + bool(endpoint); return self._many(size, lambda u: int(low) + min(int(u * n), n - 1))
    def normal(self, loc=0., scale=1., size=None): return self._many(size, lambda u: loc + scale * statistics.NormalDist().inv_cdf(min(max(u, 1e-9), 1 - 1e-9)))
    def standard_normal(self, size=None): return self.normal(size=size)
    def exponential(self, scale=1., size=None): return self._many(size, lambda u: -scale * math.log(max(1 - u, 1e-12)))
    def choice(self, a, size=None, replace=True, p=None):
        a = np.arange(a) if np.ndim(a) == 0 else np.asarray(a); steps = None if p is None else np.cumsum(p)
        if size is not None and not replace: return a[self.permutation(len(a))[:int(np.prod(size))]].reshape(np.shape(np.empty(size)) + a.shape[1:])
        k = self._many(size, lambda u: min(int(u * len(a)) if p is None else int(np.searchsorted(steps, u, "right")), len(a) - 1)); return a[k]
    def permutation(self, x): x = np.arange(x) if np.ndim(x) == 0 else np.array(x); return x[np.argsort([self._next() for _ in x], kind="stable")]
    def shuffle(self, x): x[:] = [x[i] for i in self.permutation(len(x))]
    def __getattr__(self, name):
        if name.startswith("_"): raise AttributeError(name)
        return getattr(self._more, name)      # rarer kinds of numbers: drawn at random, but the same whenever it is played again

@dataclass
class Failure:
    """A crash and all it takes to see it again. `seconds`: after the start. `speed`: of the car just before, m/s. `avoidable`: seconds before the crash at which `way_out` still worked; None if nothing that was tried did."""
    scenario: str
    seed: int
    weather: str
    dice: list
    event: str
    seconds: float
    speed: float
    avoidable: float = None
    way_out: str = None
    confirmed: bool = False
    def __repr__(self): out = "" if not self.confirmed else f"; {self.way_out} {self.avoidable:.1f} s before still avoids it" if self.avoidable else "; no way out found"; return f"{self.scenario} (seed {self.seed}, {self.weather}): {self.event} after {self.seconds:.2f} s at {self.speed * 3.6:.0f} km/h{out}"

@dataclass
class Report:
    """`tries` and `crashes`: all of them. `by_chance`: tries and crashes among those drawn at random, which is what tells how often a driver crashes; the others were aimed. `scenarios`: tries and crashes of each. `failures`: the worst first."""
    tries: int = 0
    crashes: int = 0
    by_chance: list = field(default_factory=lambda: [0, 0])
    scenarios: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    seconds: float = 12.
    def __str__(self):
        n, k = self.by_chance; rows = [f"{self.crashes} crashes in {self.tries} tries; by chance {k} in {n}"] + [f"  {s:<18} {k:>4} in {n}" for s, (n, k) in sorted(self.scenarios.items(), key=lambda x: -x[1][1] / max(x[1][0], 1))]
        return "\n".join(rows + [f"{i}. {f}" for i, f in enumerate(self.failures)])
    def save(self, path):
        with open(path, "w", encoding="utf8") as f: json.dump(asdict(self), f, indent=1)
    @staticmethod
    def load(path):
        with open(path, encoding="utf8") as f: d = json.load(f)
        return Report(**{**d, "failures": [Failure(**x) for x in d["failures"]]})
    def _open(self, failure, see):
        quiet = {k: v for k, v in self.settings.items() if k != "worlds"}
        if "cameras" not in see and "rig" not in see and quiet.get("cameras") is None and "rig" not in quiet: see["cameras"] = "front"
        env = make(**{**quiet, "device": "cpu", **see, "auto_reset": False, "max_steps": 10 ** 9}); stage = _Stage(env); stage.put(0, failure); stage.go(); return env
    def before(self, failure, policy=None, seconds=1., **see):
        """An Env whose world 0 stands `seconds` before the crash, to go on from there, for example with `what_if`. `see`: as for `replay`. Close it afterwards."""
        env = self._open(failure, see)
        for _ in range(max(round((failure.seconds - seconds) / env.dt), 0)): env.step(None if policy is None else np.broadcast_to(_numpy(policy(_one(env._look(), 0))), (env.worlds, 2)), images=False)
        env._look(); return env
    def replay(self, failure, policy=None, after=1., **see):
        """Drives a failure again, one step after the other, and gives (env, obs, flags) for each. `see`: cameras, size, outputs ... to look at it with."""
        with self._open(failure, {**see, "worlds": 1}) as env:
            obs = env._look(); yield env, obs, 0
            for _ in range(round((failure.seconds + after) / env.dt)): obs, _, _, _, info = env.step(None if policy is None else _numpy(policy(obs))); yield env, obs, int(info["flags"][0])
    def video(self, path, failure, policy=None, after=1., size=(960, 540), **see):
        """The same as a film, from the first camera."""
        from .dataset import _Video
        film = None
        for env, obs, _ in self.replay(failure, policy, after, **{"width": size[0], "height": size[1], "outputs": ("rgb",), **see}):
            p = obs["rgb"]; p = _numpy(p[0][0] if isinstance(p, list) else p[0, 0]); film = film or _Video(path, p.shape[1], p.shape[0], round(1 / env.dt)); film.add(np.ascontiguousarray(p))
        film.close(); return path

class _Stage:
    """Starts worlds with chosen scenarios instead of drawn ones."""
    def __init__(self, env, scenarios=None):
        from . import plugins
        self.env = env; self.todo = {}; self.names = names = list(scenarios or ()); self.table = table = [plugins._scenario(n) for n in names]; todo = self.todo
        def begin(world, _):
            c = todo.pop(world.index, None)
            if c is None or c.scenario == "traffic": return
            if c.scenario not in names: names.append(c.scenario); table.append(plugins._scenario(c.scenario))
            table[names.index(c.scenario)](world, Dice(c.dice, c.seed)); world.story = c.scenario
        env.scenario = begin; self.weather = ["clear"] * env.worlds
    def put(self, w, c): self.todo[w] = c; self.weather[w] = c.weather; self.env._seeds[w] = c.seed * 1_000_003; self.env.episode[w] = 0
    def go(self): self.env.weather = self.weather; self.env._ready_to_change(); self.env._restart(sorted(self.todo))

def _danger(objects, speed, ahead=3., n=8):
    """0 to 1 for each world: how hard the car would have to brake for whoever it is about to hit, as a share of what tyres can do, or how narrowly it passes someone at speed."""
    o = objects[:, :n]; there = o[..., 0] > 0; t = np.arange(.2, ahead + .01, .2, np.float32)[:, None, None]; vx, vy = o[..., 4] * np.cos(o[..., 3]) - speed[:, None], o[..., 4] * np.sin(o[..., 3])
    meets = ((_gaps(0., 0., 0., *OWN, o[..., 1] + vx * t, o[..., 2] + vy * t, o[..., 3], o[..., 5], o[..., 6]) <= .1) & there).any(0); now = _gaps(0., 0., 0., *OWN, o[..., 1], o[..., 2], o[..., 3], o[..., 5], o[..., 6])
    closing = np.maximum(-(o[..., 1] * vx + o[..., 2] * vy) / np.maximum(np.hypot(o[..., 1], o[..., 2]), .1), 0); brake = np.where(meets, closing ** 2 / (2 * np.maximum(now, .05)) / 9., 0)
    passes = np.where(there & (o[..., 1] > -2.3), np.exp(-now / .5), 0) * np.clip(speed / 6., 0, 1)[:, None]; return np.clip(np.maximum(brake, passes), 0, 1).max(-1)

def _ways_out(dt, steps):
    """Simple manoeuvres: throttle and steering for each step."""
    out = {"braking": np.tile(np.float32([-1, 0]), (steps, 1))}; n = max(round(.7 / dt), 1)
    for side, s in (("left", 1), ("right", -1)):
        for how, much in (("", .12), ("hard ", .3)):
            for first, name in ((0., f"swerving {how}{side}"), (-1., f"braking and swerving {how}{side}")): a = np.tile(np.float32([-1, 0]), (steps, 1)); a[:n] = first, s * much; a[n:2 * n] = first, -s * much; out[name] = a
    return out

def search(policy=None, scenarios="surprises", tries=500, seconds=12., worlds=32, seed=0, weather="clear", events=EVENTS[:3], aimed=.5, keep=12, explain=True, say=None, **settings):
    """Tries `tries` situations of `seconds` each and returns a `Report`. `scenarios`: "surprises" (what a good driver can cope with), "accidents" (others drive into the car), "all", a name or a list of names ("traffic": nothing but ordinary traffic). `weather`: a name, a list to draw from or "random".
    `events`: what counts as a failure. `aimed`: share of the tries that vary earlier ones instead of being drawn at random. `keep`: how many failures to report, at most three of a kind. `explain`: look for ways out.
    `say`: called with a line of text now and then, such as print. `settings`: as for `streetloom.make`; without `cameras` or `rig` the policy gets numbers only, which is fast. The same `seed` finds the same again if the policy answers the same."""
    from . import plugins, scenario as _s
    names = [f.__name__ for f in dict(all=_s.ALL, accidents=_s.ACCIDENTS, surprises=_s.SURPRISES)[scenarios]] if scenarios in ("all", "accidents", "surprises") else [scenarios] if isinstance(scenarios, str) else list(scenarios)
    known = (*plugins.names("scenario"), "traffic"); bad = [n for n in names if n not in known] + [e for e in events if e not in EVENTS]
    if bad: raise ValueError(f"unknown scenario or event {bad[0]!r}" + ("; a scenario of your own needs a name, see streetloom.plugins" if callable(bad[0]) else f"; scenarios: {', '.join(known)}; events: {', '.join(EVENTS)}"))
    skies = list(WEATHER) if weather == "random" else [weather] if isinstance(weather, str) else list(weather); bad = [w for w in skies if w not in WEATHER]
    if bad or not names: raise ValueError(f"unknown weather {bad[0]!r}; choose from {', '.join(WEATHER)}" if bad else "no scenario to try")
    if tries < 1 or not 0 <= aimed < 1 or seconds <= 0: raise ValueError("tries and seconds must be positive, and aimed at least 0 and below 1")
    for k in ("scenario", "auto_reset", "max_steps"):
        if k in settings: raise TypeError(f"{k} is set by the search")
    if "cameras" not in settings and "rig" not in settings: settings["cameras"] = None
    settings.setdefault("device", "cpu"); rng = np.random.default_rng(seed); report = Report(settings=dict(settings), seconds=float(seconds)); mask = sum(1 << EVENTS.index(e) for e in events); worlds = min(worlds, tries)
    with make(**settings, worlds=worlds, auto_reset=False, max_steps=10 ** 9) as env:
        stage = _Stage(env, [n for n in names if n != "traffic"]); running = [None] * worlds; pool = {}; found = []; given = [0]; steps = max(round(seconds / env.dt), 1)
        def draw():
            if given[0] >= tries: return None
            given[0] += 1
            if pool and rng.random() < aimed:      # near one of the closest so far; whoever has had many descendants steps back
                there = [n for n in names if pool.get(n)]; w = np.array([max(p[0] for p in pool[n]) ** 2 / (1 + report.scenarios[n][1]) for n in there]) + 1e-6; one = pool[there[rng.choice(len(there), p=w / w.sum())]]      # where it gets close, and rather where there have been few crashes
                k = rng.choice(len(one), min(len(one), 4), replace=False); best = max(k, key=lambda i: one[i][0] - .05 * one[i][2]); one[best][2] += 1; p = one[best][1]; d = np.array(p.dice); change = rng.random(DICE) < .35; change[rng.integers(DICE)] = True
                d = np.where(change, d + rng.normal(0, .12, DICE), d); d = np.abs(d); d = np.where(d > 1, 2 - d, d).clip(0, 1); return Failure(p.scenario, p.seed if rng.random() < .8 else int(rng.integers(2 ** 31)), p.weather if rng.random() < .9 else str(rng.choice(skies)), d.tolist(), "", 0., 0.), False
            return Failure(str(rng.choice(names)), int(rng.integers(2 ** 31)), str(rng.choice(skies)), rng.random(DICE).tolist(), "", 0., 0.), True
        def fill(free):
            for w in free:
                running[w] = draw()
                if running[w]: stage.put(w, running[w][0]); worst[w] = 0.; speed[w] = 0.
            if stage.todo: stage.go()
        worst, speed = np.zeros(worlds), np.zeros(worlds); fill(range(worlds)); told = 0
        while any(running):
            obs = env._look() if policy is not None else None; f, ego, _, _, _ = env._advance(None if policy is None else _numpy(policy(obs))); worst = np.maximum(worst, _danger(env._objects, ego[:, 3])); free = []
            for w in range(worlds):
                if not running[w]: continue
                c, chance = running[w]; flags = int(f[w]); hit = flags & mask; over = flags & (HITS | 8 | 32 | 64) or env.steps[w] >= steps
                if not hit and not over: speed[w] = ego[w, 3]; continue
                report.tries += 1; report.by_chance[0] += chance; n = report.scenarios.setdefault(c.scenario, [0, 0]); n[0] += 1
                if hit: c.event = next(e for k, e in enumerate(EVENTS) if hit >> k & 1); c.seconds = round(float(env.steps[w] * env.dt), 3); c.speed = round(float(speed[w]), 2); report.crashes += 1; report.by_chance[1] += chance; n[1] += 1; found.append(c)
                one = pool.setdefault(c.scenario, []); one.append([.9 if hit else float(worst[w]), c, 0]); one.sort(key=lambda p: -p[0] + .05 * p[2]); del one[12:]; free.append(w)
            if free: fill(free)
            if say and report.tries * 10 // tries > told: told = report.tries * 10 // tries; say(f"{report.tries} of {tries} tries, {report.crashes} crashes")
        kinds = {}
        for c in sorted(found, key=lambda c: -c.speed * (2. if c.event == "hit_person" else 1.)):      # the hardest first
            same = kinds.setdefault((c.scenario, c.event), [])
            if len(same) < 3 and all(c.seed != o.seed for o in same): same.append(c); report.failures.append(c)
            if len(report.failures) == keep: break
        if explain and report.failures:
            if say: say(f"looking for ways out of {len(report.failures)} of them")
            for at in range(0, len(report.failures), worlds): _explain(env, stage, policy, report.failures[at:at + worlds])
    return report

def _explain(env, stage, policy, failures, back=4., every=.25):
    """Drives failures again, side by side, and looks for the last moment from which a simple manoeuvre would have helped."""
    n = len(failures); crash = [round(f.seconds / env.dt) for f in failures]; moments = [[] for _ in failures]; gap = max(round(every / env.dt), 1)
    for w, f in enumerate(failures): stage.put(w, f)
    stage.go()
    for t in range(max(crash)):
        for w in range(n):
            left = crash[w] - t
            if left > 0 and left % gap == 0 and left * env.dt <= back + 1e-6: moments[w].append((left, env.save(w)))
        obs = env._look() if policy is not None else None; flags = env._advance(None if policy is None else _numpy(policy(obs)))[0]
        for w, f in enumerate(failures):
            if t + 1 == crash[w]: f.confirmed = bool(int(flags[w]) >> EVENTS.index(f.event) & 1)
    horizon = round((back + 2.) / env.dt); ways = _ways_out(env.dt, horizon)
    for f, saved in zip(failures, moments):
        if not f.confirmed: continue
        runs = [(left, m, name, a) for left, m in reversed(saved) for name, a in ways.items()]; at = 0
        while at < len(runs) and f.avoidable is None:      # the latest moments first
            part = runs[at:at + env.worlds]; at += len(part); longest = max(r[0] for r in part) + round(2. / env.dt); out = env._futures([(r[2], r[3]) for r in part], [r[1] for r in part], longest, False)
            good = [r for r, o in zip(part, out) if not o.ended or o.ended == "trip_end"]
            if good: f.avoidable, f.way_out = round(good[0][0] * env.dt, 3), good[0][2]

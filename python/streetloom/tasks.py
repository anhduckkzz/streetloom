"""Tasks with a goal, a time limit and a score, for agents that call tools and for policies that map observations to actions.

    results = streetloom.tasks.evaluate(policy, seeds=3)                         # policy(obs) -> throttle and steering; None: the built-in driver
    results = streetloom.tasks.evaluate(agent=my_agent, tasks=["turn_left"])     # my_agent(session) calls tools until session.task.result is there
    print(results); results.save("results.json")

A task of your own:

    def setup(session, run): session.place("truck", 40, name="truck")
    def check(session, run): return session.actor("truck").ahead < -10           # True: achieved; a text: failed, and why; else it goes on
    streetloom.plugins.register("task", "pass_the_truck", streetloom.tasks.Task("Get past the truck ahead.", check, setup, seconds=40))

Hitting something, leaving the road and leaving the route always end a task. The score is 100 for a goal achieved without a mistake, divided by 1 + the cost of each red light run (see `scenario.Score.COST`); a task that is not achieved gets 0.
"""
import json, math
from dataclasses import asdict, dataclass, field
import numpy as np
from .branching import ENDS, EVENTS, _numpy
from .scenario import SURPRISES, Score

@dataclass
class Task:
    """`about`: what to achieve, as the agent reads it. `check(session, run)`: after every step; True when it is achieved, a text when it has failed. `setup(session, run)`: arranges the world. `run.memo` is a dict of your own for this run.
    `seconds`: the time limit. `start`: settings as for `streetloom.make`."""
    about: str
    check: object
    setup: object = None
    seconds: float = 60.
    start: dict = field(default_factory=dict)

class Run:
    """One try at a task. `result`: None while it goes on, then "achieved" or "failed"; `reason`: why it failed."""
    def __init__(self, name, task): self.name, self.about, self.limit = name, task.about, task.seconds; self.memo = {}; self.result = self.reason = None; self.score = Score(1.); self.metres = 0.; self.took = 0.
    def step(self, s, flags, progress):
        if self.result: return
        from .plugins import get
        self.metres += progress; self.score.add(flags, progress); self.took = s.world.seconds
        if flags & ENDS: return self.end(next(e for k, e in enumerate(EVENTS) if flags & ENDS & 1 << k))
        r = get("task", self.name).check(s, self)
        if isinstance(r, str): self.end(r)
        elif r is not None and bool(r): self.end()
        elif self.took >= self.limit - 1e-6: self.end("out of time")
    def end(self, reason=None): self.result = "failed" if reason else "achieved"; self.reason = reason
    @property
    def points(self): return 0. if self.result != "achieved" else 100. / (1. + sum(Score.COST[n] * k for n, k in self.score.events.items()))
    def numbers(self):
        out = dict(name=self.name, goal=self.about, state=self.result or "running", seconds_left=round(max(self.limit - self.took, 0.), 2), metres=round(self.metres, 1), red_lights_run=self.score.events["red_light"])
        if self.result: out.update(score=round(self.points, 1), seconds=round(self.took, 2), **({"reason": self.reason} if self.reason else {}))
        return out

# ---- the tasks that come with it
def _on(s, run, fits, back):
    """Puts the car on a lane that fits, `back` metres before its stop line or end, and clears the road."""
    w = s.world; m = s.env.map; rng = np.random.default_rng([s.settings["seed"], 11]); from .pilot import along
    from .hdmap import heading
    rows = [l for l in m.lanes.values() if l["junction"] is None and along(l["points"])[-1] > back + 15 and fits(l)]
    if not rows: raise ValueError("this map has no place for the task; choose another map")
    l = rows[int(rng.integers(len(rows)))]; at = along(l["points"]); d = (l["stop"] if l["stop"] is not None else at[-1]) - back; p = l["points"]; x, y = (float(np.interp(d, at, p[:, k])) for k in (0, 1)); yaw = float(heading(p)[min(int(np.searchsorted(at, d)), len(p) - 1)])
    w.clear(); w.ego.place(x, y, yaw, min(8., l["speed_limit"])); s.refresh(); s._calm(); return l
def _light(s, run):
    m = s.env.map; _on(s, run, lambda l: l["stop"] is not None and any(n in m.lights for n in m.lights_of(l["id"])), 60.); w = s.world; run.memo.update(light=w.light_ahead(), still=0)
    if run.memo["light"] is None: raise ValueError("this map has no traffic light for the task")
    w.set_light(run.memo["light"], "red"); s.refresh()
def _lit(s, run):
    k = run.memo; w = s.world; o = s.obs["ego"][0]
    if run.score.events["red_light"]: return "ran the red light"
    if not k.get("go"):
        k["still"] = k["still"] + 1 if abs(float(o[3])) < .1 and 0 <= float(o[10]) < 9. and int(o[9]) else 0
        if k["still"] * s.env.dt >= 1.: k["go"] = w.seconds; w.set_light(k["light"], "green")
        return None
    l = s.env.map.lanes.get(int(w.ego.lane)); k["in"] = k.get("in") or bool(l and l["junction"] is not None); return k["in"] and l and l["junction"] is None
def _turn(turn):
    def setup(s, run):
        m = s.env.map; _on(s, run, lambda l: any(m.lanes[n]["turn"] == turn and m.lanes[n]["next"] for n in l["next"]), 45.); s.go_to(turn=turn)
    return setup
def _arrived(s, run): return bool(s.goal and s.goal.get("arrived"))
def _far(s, run):
    m = s.env.map; rng = np.random.default_rng([s.settings["seed"], 12]); l = m.lanes[int(s.world.ego.lane)]
    from .pilot import along
    d = -s.world.ego.s
    while d < 350. and l["next"]: d += along(l["points"])[-1]; l = m.lanes[l["next"][int(rng.integers(len(l["next"])))]]
    while l["junction"] is not None and l["next"]: l = m.lanes[l["next"][0]]
    s.go_to(lane=l["id"])
def _beside(s, run): l = _on(s, run, lambda l: l["left"] and l["left"]["same_direction"] and l["left"]["change"], 160.); run.memo["to"] = l["left"]["lane"]
def _over(s, run): o = s.obs["ego"][0]; return int(s.world.ego.lane) == run.memo["to"] and abs(float(o[6])) < .5
def _spot(s, run): l = _on(s, run, lambda l: True, 90.); w = s.world; run.memo.update(at=list(w.point(50.)))
def _stands(s, run):
    a, b = s.place_of(*run.memo["at"]); v = abs(float(s.obs["ego"][0][3])); return True if v < .05 and math.hypot(a, b) < 2. else "drove past the point" if a < -4. else None
def _safe(s, run): return None if run.took < 25. else True if run.metres >= 10. else "hardly moved"
TASKS = dict(reach_destination=Task("Drive to the destination, some 350 metres along the road, in ordinary traffic. `status` tells where it is.", _arrived, _far, 150.), turn_left=Task("Turn left at the next junction.", _arrived, _turn("left"), 60.), turn_right=Task("Turn right at the next junction.", _arrived, _turn("right"), 60.),
             red_light=Task("The traffic light ahead is red. Stop at most 9 metres before the line, wait until it turns green, then cross the junction.", _lit, _light, 60.), change_lane=Task("Move to the lane on the left and stay near its middle.", _over, _beside, 20.), stop_at_point=Task("Come to a stand within 2 metres of the point that was 50 metres straight ahead at the start.", _stands, _spot, 40.))
def _named(f): about = " ".join((f.__doc__ or f.__name__.replace("_", " ")).split()); return Task(f"Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: {about}", _safe, None, 30., dict(scenario=f.__name__))
TASKS.update({f.__name__: _named(f) for f in SURPRISES if f.__name__ not in TASKS})

def begin(s, name, seed=0, map=None, weather="clear", cameras="front", **settings):
    """Starts a task in a session."""
    from .plugins import get
    t = get("task", name); k = dict(map="region", weather=weather, cameras=cameras, width=960, height=540, **({"outputs": ("rgb", "depth", "semantic", "instance")} if cameras else {})); k.update(t.start); k.update({**settings, **({"map": map} if map else {})}); s.begin(seed=seed, **k); run = Run(name, t)
    if t.setup: t.setup(s, run); s.refresh()                                           # the first look already knows the way to the goal
    s.log = []; s._metres = 0.; s.task = run; return run

@dataclass
class Results:
    """`rows`: one dict for each try, with task, seed, state, score, reason, seconds, metres."""
    rows: list
    @property
    def score(self): return float(np.mean([r["score"] for r in self.rows])) if self.rows else 0.
    @property
    def achieved(self): return float(np.mean([r["state"] == "achieved" for r in self.rows])) if self.rows else 0.
    def by_task(self): names = dict.fromkeys(r["name"] for r in self.rows); return {n: Results([r for r in self.rows if r["name"] == n]) for n in names}
    def __str__(self):
        rows = [f"score {self.score:.1f}, {self.achieved:.0%} of {len(self.rows)} tries achieved"]
        for n, r in self.by_task().items(): why = sorted({x["reason"] for x in r.rows if x.get("reason")}); rows.append(f"  {n:<20} {r.score:5.1f}  {r.achieved:>4.0%}" + (f"  {', '.join(why)}" if why else ""))
        return "\n".join(rows)
    def save(self, path):
        with open(path, "w", encoding="utf8") as f: json.dump(dict(score=self.score, achieved=self.achieved, tasks={n: dict(score=r.score, achieved=r.achieved) for n, r in self.by_task().items()}, rows=self.rows), f, indent=1)

def evaluate(policy=None, tasks=None, seeds=3, agent=None, say=None, **settings):
    """Tries every task once for each seed and returns `Results`. `policy(obs)` returns throttle and steering, (1, 2); None lets the built-in driver drive, which reads the goal from the route. `agent(session)` is called once for each try
    instead and uses tools; the try ends when it returns. `tasks`: names, all unless given. `seeds`: how many, or a list. `settings`: as for `streetloom.make`; without cameras the policy gets numbers only."""
    from .plugins import names; from .tools import Session
    if policy is not None and agent is not None: raise ValueError("give a policy or an agent")
    rows = []; settings.setdefault("cameras", "front" if agent else None)
    with Session() as s:
        for n in [tasks] if isinstance(tasks, str) else tasks or names("task"):
            for seed in range(seeds) if isinstance(seeds, int) else seeds:
                run = begin(s, n, seed, **settings)
                if agent: agent(s); run = s.task or run      # going back in time puts another in its place
                while not agent and not run.result: s.advance(None if policy is None else _numpy(policy(s.obs)).reshape(-1)[:2], images=policy is not None and bool(settings["cameras"]))
                if not run.result: run.end("gave up")
                rows.append(dict(run.numbers(), seed=seed)); say and say(f"{n}, seed {seed}: {run.result}{', ' + run.reason if run.reason else ''}")
    return Results(rows)

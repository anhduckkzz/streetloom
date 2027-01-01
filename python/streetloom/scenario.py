"""Scenarios: place and steer single cars and people, and let things happen when something else does.

    from streetloom import scenario
    def cut_in(world, rng):                                   # runs whenever a world starts; draw every number from rng
        car = world.car(ahead=-12, lane=1, speed=11)          # 12 m behind the ego, one lane to its left
        world.when(lambda w: car.ahead > 10, lambda: car.change_lane(-1))
        world.when(lambda w: car.ahead > 18, lambda: car.brake(5))
    env = streetloom.make(scenario=cut_in)                      # or scenario=scenario.hard_brake, scenario.pick(scenario.hard_brake, ...)

A car that you place drives like the rest of the traffic until you tell it otherwise, and stays until the world starts again. `lane` counts from the
ego's lane, positive to the left. Places are metres in the city; `World.point` gives those ahead of the ego. The number of cars and people is
fixed when the simulator is made (vehicles=, pedestrians=): placing one takes the place of whoever is farthest away.
"""
import math
import numpy as np

KINDS = ("sedan", "coupe", "hatch", "wagon", "suv", "mini", "taxi", "pickup", "van", "minibus", "truck", "bus",
         "crossover", "esuv", "bigsuv", "offroad", "compact", "hothatch", "fastback", "saloon", "classic",
         "boxy", "mpv", "panel", "kei", "minitruck", "school", "box", "commuter", "supermini", "softroader",
         "executive", "notchback", "police", "esedan", "liftback", "micro", "cityev", "retro", "tallwagon", "estate", "allroad", "smallsuv", "coupesuv", "longsuv", "trail",
         "familyvan", "cab", "singlecab", "longbed", "highroof", "shuttle", "ambulance", "parcel", "coach", "flatbed", "tipper", "garbage", "tanker", "fire",
         "motorbike", "motorbike_woman", "scooter", "scooter_woman",   # with their riders
         "cyclist", "cyclist_woman", "cyclist_child")   # the last three are people on bicycles
ADULTS = 8   # `type` of a person: from this number on they are children
FIELDS = ("kind", "id", "x", "y", "z", "yaw", "slope", "bank", "speed", "acceleration", "length", "width", "height", "type", "lamps", "state", "lane", "s", "lateral", "extra")
LIGHT_COLORS = ("green", "yellow", "red")
BRAKE_LAMP, LEFT_LAMP, RIGHT_LAMP = 1, 2, 4; PLACED, OFF_LANE, WRECK, CHANGING, FALLEN = 1, 2, 4, 8, 16
_PLACE, _AHEAD, _HIDE, _RELEASE, _WILL, _LANE, _SPEED, _POSE, _PERSON, _WALK, _ROUTE, _PATCH, _CLEAR, _TIME, _LOOK, _FALL, _GROUND, _LIGHT, _GEAR, _HERE = range(20)
_WILLS = dict(max_speed=0, braking=1, gap=2, room=3, offset=4, ignore_lights=5, ignore_signs=6, ignore_cars=7, ignore_people=8, change_lanes=9, briskness=10)

class Actor:
    """The ego, a car or a person. Everything in FIELDS can be read as an attribute."""
    def __init__(self, world, number): self.world, self.number = world, number
    def __getattr__(self, name):
        if name in FIELDS: return float(self.world.actors[self.number, FIELDS.index(name)])
        raise AttributeError(name)
    def __repr__(self): return f"{type(self).__name__}({self.number}: x={self.x:.1f}, y={self.y:.1f}, speed={self.speed:.1f})"
    def _order(self, what, *v): self.world.env.order(self.world.index, what, self.number, *v); self.world._stale = True; return self
    @property
    def _rel(self):
        a = self.world.actors; e = a[0]; m = a[self.number]; h = self.world.size / 2; dx, dy = ((m[k] - e[k] + h) % (2 * h) - h for k in (2, 3)); c, s = math.cos(e[5]), math.sin(e[5]); return dx * c + dy * s, dy * c - dx * s
    @property
    def ahead(self): """Metres in front of the ego, between centres."""; return self._rel[0]
    @property
    def left(self): return self._rel[1]
    @property
    def distance(self): return math.hypot(*self._rel)
    @property
    def seconds_away(self):
        """Seconds until the ego gets here if both keep their speed; infinite if it does not come closer."""
        d = self.distance; v = self.world.ego.speed - self.speed * math.cos(self.yaw - self.world.ego.yaw); return d / v if v > .01 and self.ahead > 0 else math.inf
    @property
    def there(self): return self.kind != 0
    def hide(self): return self._order(_HIDE)
    def release(self): """Back into the ordinary traffic."""; return self._order(_RELEASE)

class Ego(Actor):
    def place(self, x, y, yaw, speed=0.): return self._order(_POSE, x, y, yaw, speed)
    def drive_to(self, x, y): """Plans the route to a place. The autopilot follows it, and so does the route in the observations."""; return self._order(_ROUTE, x, y)
    def set_speed(self, v): return self._order(_SPEED, v)
    def tune(self, **k):
        """How the built-in driver drives the ego, as `Car.tune`, until the world starts again. The ignore_ settings are yes or no, and there is no offset. Your own actions take no notice of it."""
        return Car.tune(self, **k)
    def brake(self, hard=6., to=0.): """The built-in driver slows down at `hard` m/s² to the speed `to` and keeps it."""; return Car.brake(self, hard, to)
    def go_on(self): return Car.go_on(self)
    def change_lane(self, to, warn=0.): """The built-in driver moves to the lane on the left (1) or right (-1) as soon as there is room. It forgets where `drive_to` was leading."""; return self._order(_LANE, to, 1. - warn)
    def find_lane(self): """After you steered it into the next lane of its direction: it belongs to that lane from now on, in `lane`, in the observations and for the built-in driver. Forgets where `drive_to` was leading. Returns whether the lane is another one."""; return bool(self._order(_HERE))
    @property
    def reverse(self): """Whether the ego is in reverse gear: then throttle below 0 drives it backwards, up to 4 m/s, and above 0 brakes. To be set while it stands; needs tyres=True. The built-in driver never uses it."""; return bool(self.world._ask(_GEAR, None))
    @reverse.setter
    def reverse(self, on):
        if on and not getattr(self.world.env, "_made", {}).get("tyres", True): raise ValueError("reverse needs tyres=True")
        self._order(_GEAR, 1 if on else 0)

class Car(Actor):
    def tune(self, **k):
        """How this car drives: max_speed (m/s), braking (m/s², how hard it slows to that), gap (seconds to the car ahead), room (metres kept when standing),
        offset (metres left of the lane's centre), ignore_lights, ignore_signs, ignore_cars, ignore_people (chance from 0 to 1, drawn anew in every lane), change_lanes (on its own), briskness (share of the speed limit)."""
        for n, v in k.items():
            if n not in _WILLS: raise ValueError(f"unknown setting {n!r}; choose from {tuple(_WILLS)}")
            self._order(_WILL, _WILLS[n], v)
        return self
    def brake(self, hard=6., to=0.): """Slows down at `hard` m/s² to the speed `to` and keeps it."""; return self.tune(braking=hard, max_speed=to)
    def go_on(self): return self.tune(max_speed=math.inf, braking=2.6)
    def change_lane(self, to, warn=0.): """To the lane on the left (1) or right (-1) as soon as there is room. `warn`: seconds it indicates before."""; return self._order(_LANE, to, 1. - warn)
    def set_speed(self, v): return self._order(_SPEED, v)
    def drive_to(self, x, y): return self._order(_ROUTE, x, y)
    def fall(self, side=1): """Only for who rides on two wheels: the bicycle, motorbike or scooter goes over to the left (1) or right (-1) and its rider comes off, where a place among the pedestrians is free. If something stands on that side, both go to the other."""; return self._order(_FALL, side)
    def put(self, x, y, yaw, speed=0.): """Anywhere, off the lanes. It goes straight on at `speed`; call this on every step to lead it along a path of your own."""; return self._order(_POSE, x, y, yaw, speed)

class Person(Actor):
    def walk(self, pace=1.4, to=None): """Walks on, or with `to` straight to a new place. Pace 0 stops. Someone on the ground gets up first."""; return self._order(_WALK, pace, *(to or ()))
    def fall(self, side=1): """Stumbles and falls to the left (1) or right (-1), an arm out to break the fall, and stays down until `walk` is called."""; return self._order(_FALL, side)

class World:
    def __init__(self, env, index): self.env, self.index = env, index; self._rows = 1 + env._cars + env._people; self._a = np.zeros((self._rows, len(FIELDS))); self._about = np.zeros(7); self.story = None; self._triggers = []; self._stale = True; self.ego = Ego(self, 0)
    def _begin(self): self._triggers = []; self._stale = True; self.story = None
    def _tick(self):
        self._stale = True
        if self._triggers:
            fired = [t for t in self._triggers if t[0](self)]; self._triggers = [t for t in self._triggers if t not in fired or t[2]]
            for _, act, _ in fired: act()
        self._stale = True
    def _read(self):
        if self._stale: self.env._actors(self.index, self._a, self._about); self._stale = False
    def _read_about(self): self._stale = True; self._read(); return self._about
    @property
    def actors(self): """One row for each actor, see FIELDS: the ego, then cars, then people. kind 0: nobody."""; self._read(); return self._a
    @property
    def time(self): """Seconds on the clock of the traffic lights. It does not start at 0."""; self._read(); return float(self._about[0])
    @property
    def seconds(self): """Seconds since this world started."""; return float(self.env.steps[self.index] * self.env.dt)
    @property
    def origin(self): """Where (0, 0) of the OpenDRIVE map lies in the city."""; self._read(); return tuple(self._about[3:5])
    @property
    def size(self): """The city repeats after this many metres."""; self._read(); return float(self._about[5])
    def cars(self): return [Car(self, i) for i in range(1, 1 + self.env._cars) if self.actors[i, 0]]
    def people(self): return [Person(self, i) for i in range(1 + self.env._cars, self._rows) if self.actors[i, 0]]
    def point(self, ahead, left=0.): """A place relative to the ego, straight ahead."""; e = self.ego; c, s = math.cos(e.yaw), math.sin(e.yaw); return e.x + ahead * c - left * s, e.y + ahead * s + left * c
    def _new(self, cls, *a): self._stale = True; k = self.env.order(self.index, *a); self._stale = True; return cls(self, k)
    @staticmethod
    def _kind(kind):
        if kind not in KINDS: raise ValueError(f"unknown car {kind!r}; choose from {KINDS}")
        return KINDS.index(kind)
    def car(self, ahead=None, lane=0, at=None, yaw=None, speed=0., kind="sedan", **tune):
        """A car on the ego's route `ahead` metres before it (negative: behind) or on the lane nearest to `at`. `tune`: see Car.tune."""
        c = self._new(Car, _AHEAD, 0, ahead, lane, speed, self._kind(kind)) if at is None else self._new(Car, _PLACE, 0, *at, speed, self._kind(kind), yaw); return c.tune(**tune) if tune else c
    def person(self, start, to=None, pace=0., who=None): """Someone who walks from `start` to `to`. With pace 0 they stand until `walk` is called. `who`: "adult", "child" or the number of a character."""; return self._new(Person, _PERSON, 0, *start, *(to or start), pace, {"adult": -1, "child": -2}.get(who, who))
    def slippery(self, at, radius=5., grip=.15): """A round patch with its own grip: 1 dry asphalt, 0.7 wet, 0.3 snow, 0.1 ice. Needs tyres=True."""; self.env.order(self.index, _PATCH, 0, *at, radius, grip)
    def _ask(self, what, *v): """An order that changes nothing, so a recording need not know."""; return getattr(self.env, "_query", self.env.order)(self.index, what, 0, *v)
    def _lamp(self, number):
        m = self.env.map; l = m.lights.get(number) or next((v for v in m.lights.values() if v["arm"] == number), None)
        if l is None: raise ValueError(f"there is no traffic light {number}")
        return l
    def light(self, number): """green, yellow or red: what a traffic light shows now, by its number in `env.map.lights` or in the boxes."""; l = self._lamp(number); return LIGHT_COLORS[self._ask(_LIGHT, l["junction"], l["phase"], None)]
    def set_light(self, number, color, others=True):
        """Sets a traffic light to "green", "yellow" or "red", and with it all that change together with it; None: by the clock again. It stays so until the world starts again. `others`: those of the crossing roads turn red for a green
        light, and follow the clock again with None."""
        if color is not None and color not in LIGHT_COLORS: raise ValueError(f"a light is {', '.join(LIGHT_COLORS)} or None")
        l = self._lamp(number); j = self.env.map.junctions[l["junction"]]
        for p in range(j["phases"]):
            if p == l["phase"]: self.env.order(self.index, _LIGHT, 0, j["id"], p, -1 if color is None else LIGHT_COLORS.index(color))
            elif others and color in (None, "green"): self.env.order(self.index, _LIGHT, 0, j["id"], p, -1 if color is None else 2)
        self._stale = True
    @property
    def lights_set(self): """How many groups of traffic lights do not follow the clock."""; return self._ask(_LIGHT, -1, -1)
    def light_ahead(self):
        """Number of the traffic light that the ego comes to next, as in `env.map.lights`, or None if the next junction has none."""
        m = self.env.map; e = self.ego; lane = m.lanes.get(int(e.lane))
        for _ in range(6):
            if lane is None or lane["junction"] is not None and lane["id"] != int(e.lane): return None
            own = [n for n in m.lights_of(lane["id"]) if n in m.lights] if lane["junction"] is None else []
            if own: return min(own, key=lambda n: float(np.hypot(*m._wrap(np.asarray(m.lights[n]["point"][:2]) - (e.x, e.y)))))
            if not lane["next"] or lane["junction"] is None and any(m.lanes[n]["junction"] is not None for n in lane["next"]): return None
            lane = m.lanes[lane["next"][0]]
        return None
    def clear(self, cars=True, people=True): """Removes everybody."""; self.env.order(self.index, _CLEAR, 0, (1 if cars else 0) + (2 if people else 0)); self._stale = True
    def when(self, condition, action, again=False): """Before each step `condition(world)` is asked; when it holds, `action()` is called, once unless `again`."""; self._triggers.append((condition, action, again))

# ---- ready-made
def _try(world, make, places):
    for p in places:
        try: return make(p)
        except ValueError: pass
def hard_brake(world, rng):
    """The car ahead brakes hard for no visible reason, and goes on later."""
    lead = _try(world, lambda d: world.car(ahead=d, speed=world.ego.speed + 1, change_lanes=False), rng.uniform(18, 40, 6)); hard, wait = rng.uniform(4, 8), rng.uniform(3, 8)
    if lead: t = world.seconds + rng.uniform(2, 6); world.when(lambda w: w.seconds > t, lambda: lead.brake(hard)); world.when(lambda w: w.seconds > t + wait, lead.go_on)
def _over(c, side, rng):
    try: c.change_lane(side, warn=float(rng.uniform(0, 1)))
    except ValueError: pass   # its lane has just ended
def cut_in(world, rng):
    """A car overtakes in the next lane and moves over just in front."""
    for side in (1, -1):
        c = _try(world, lambda d: world.car(ahead=-d, lane=side, speed=world.ego.speed + 3, change_lanes=False, briskness=1.3), rng.uniform(6, 16, 4))
        if c: gap = rng.uniform(8, 16); world.when(lambda w: c.ahead > gap, lambda: _over(c, -side, rng)); return
def _ground(world, ahead, left, half=(.3, .3)):
    """What is there: whether it is road, and whether something that never moves stands in the way."""
    k = world.env.order(world.index, _GROUND, 0, *world.point(ahead, left), world.ego.yaw, *half); return bool(k & 1), bool(k & 2)
def _kerb(world, d, side):
    """Metres from the ego's lane to where the road ends on the left (1) or right (-1), `d` metres ahead."""
    return next((float(y) for y in np.arange(1.2, 24., .2) if not _ground(world, d, side * y)[0]), None)
def _spot(world, rng, near, far):
    """Metres ahead to a place between junctions, with a kerb on both sides and nothing parked in the way of who crosses there; and the metres to both kerbs, right and left."""
    knots = [p["points"] for p in world.env.lanes(world.index, far + 25.) if p["kind"] in ("stop", "way", "crossing")]; x = np.concatenate([k[np.abs(k[:, 1]) < 12, 0] for k in knots]) if knots else np.zeros(0); last = None
    for d in rng.uniform(near, far, 24):
        ends = [_kerb(world, d, side) for side in (-1, 1)]
        if None in ends or max(ends) > 20: continue
        last = last or (float(d), *ends)
        if len(x) and np.abs(x - d).min() < 9: continue
        if all(abs((_kerb(world, d + e, -1) or 99) - ends[0]) < .5 for e in (-8, 8)) and not any(_ground(world, d, y, (.45, .3))[1] for y in np.arange(-ends[0] - .5, ends[1] + .5, .5)): return (float(d), *ends)
    return last or (float(rng.uniform(near, far)), 5., 9.)
def person_steps_out(world, rng):
    """Someone stands at the kerb and walks into the road when the ego is close."""
    d, right, left = _spot(world, rng, 25, 60); side, pace, late = int(rng.choice((-1, 1))), rng.uniform(1.2, 2.5), rng.uniform(1.5, 3.5); ends = {-1: right, 1: left}
    p = world.person(world.point(d, side * (ends[side] + .4)), world.point(d, -side * (ends[-side] + 1.))); late += max(ends[side] - 5., 0.) / pace; world.when(lambda w: p.seconds_away < late, lambda: p.walk(pace))
def broken_down(world, rng):
    """A car stands in the ego's lane."""
    _try(world, lambda d: world.car(ahead=d, speed=0., max_speed=0., kind=str(rng.choice(("sedan", "van", "truck")))), rng.uniform(40, 90, 6))
def _child(world, rng, late, pace):
    # From the pavement on the right. A parked van hides the child until it runs, unless a car already stands there.
    d, right, left = _spot(world, rng, 28, 55); y = -right + 1.15
    for x in rng.uniform(4.2, 5., 3):
        if not _ground(world, d - x, y, (3., 1.))[1]: c = world.car(ahead=d, kind="van"); c.put(*world.point(d - x, y), world.ego.yaw, 0.); break
    p = world.person(world.point(d, -right - .6), world.point(d, left + 1.), who="child"); late += max(right - 5., 0.) / pace
    world.when(lambda w: p.seconds_away < late, lambda: p.walk(pace)); return p
def child_runs_out(world, rng):
    """A child runs into the road from behind a parked van."""
    _child(world, rng, rng.uniform(1.4, 2.6), rng.uniform(2.6, 4.))
def children_play(world, rng):
    """Children on the pavement; one runs across, the next follows a moment later."""
    d, edge, left = _spot(world, rng, 30, 55); late = rng.uniform(1.6, 3.) + max(edge - 5., 0.) / 3; two = []
    for i in range(int(rng.integers(3, 6))):
        x = d + (rng.uniform(-.3, .3) if i < 2 else rng.uniform(-4, 4)); p = world.person(world.point(x, -edge - rng.uniform(.6, 2.5)), world.point(x + rng.uniform(-.4, .4), left + 1.), who="child"); two.append(p)
    world.when(lambda w: two[0].seconds_away < late, lambda: two[0].walk(float(rng.uniform(2.5, 4)))); world.when(lambda w: two[0].speed > 0 and two[0].left > -1, lambda: two[1].walk(float(rng.uniform(2.5, 4))))
def person_falls(world, rng):
    """Someone crosses in good time, stumbles in the middle of the lane and lies there for a while."""
    d, edge, left = _spot(world, rng, 35, 60); goal = world.point(d, left + 1.); p = world.person(world.point(d, -edge - .5), goal, who=str(rng.choice(("adult", "child")))); wait = rng.uniform(4, 9); at = []
    world.when(lambda w: p.seconds_away < rng_late, lambda: p.walk(1.7)); rng_late = rng.uniform(4, 6) + max(edge - 5., 0.) / 1.7
    def down(): p.fall(int(rng.choice((-1, 1)))); at.append(world.seconds)
    world.when(lambda w: p.left > -.4 and p.speed > 0, down); world.when(lambda w: at and w.seconds > at[0] + wait, lambda: p.walk(1.2, goal))
def _cyclist(world, rng, places, **k): return _try(world, lambda d: world.car(ahead=d, speed=4.5, kind=str(rng.choice(KINDS[-3:])), change_lanes=False, **k), places)
def cyclist_falls(world, rng):
    """A cyclist on the right of the lane goes down just before the car gets there."""
    c = _cyclist(world, rng, rng.uniform(16, 32, 6)); late = rng.uniform(1.5, 3.2)
    if c: t = world.seconds + rng.uniform(4, 9); world.when(lambda w: c.seconds_away < late or w.seconds > t, lambda: c.fall(1 if rng.random() < .75 else -1))
def cyclist_swerves(world, rng):
    """A cyclist rides on the right of the lane and suddenly swings out to the left."""
    c = _cyclist(world, rng, rng.uniform(14, 30, 6), ignore_cars=1.); late = rng.uniform(1.5, 3.)
    if c: t = world.seconds + rng.uniform(4, 9); world.when(lambda w: c.seconds_away < late or w.seconds > t, lambda: c.tune(offset=1.4))
def sudden_stop(world, rng):
    """The car ahead stops as hard as it can, from a short distance."""
    lead = _try(world, lambda d: world.car(ahead=d, speed=world.ego.speed + 1, change_lanes=False), rng.uniform(9, 18, 6)); t = world.seconds + rng.uniform(2, 6)
    if lead: world.when(lambda w: w.seconds > t, lambda: lead.brake(9.))
def pile_up(world, rng):
    """A chain accident: the first of a row of cars stops dead, and the ones behind it see it too late."""
    row = []; d = rng.uniform(22, 30)
    for _ in range(int(rng.integers(3, 6))):
        c = _try(world, lambda x: world.car(ahead=x, speed=max(world.ego.speed, 9.), kind=str(rng.choice(("sedan", "hatch", "suv", "van", "wagon", "mpv", "minitruck"))), change_lanes=False), (d, d + 1.5, d + 3))
        if c is None: break
        row.append(c); d = c.ahead + rng.uniform(8.5, 12)
    if len(row) < 2: return
    t = world.seconds + rng.uniform(1.5, 4)
    def stop():
        row[-1].brake(9.)
        for c, front in zip(row, row[1:]):   # brakes where it needs about twice the way that is left
            c.tune(ignore_cars=1., max_speed=max(c.speed, 7.)); k = rng.uniform(.35, .6); world.when(lambda w, c=c, f=front, k=k: abs(math.remainder(c.x - f.x, w.size)) ** 2 + abs(math.remainder(c.y - f.y, w.size)) ** 2 < ((c.length + f.length) / 2 + .8 + k * c.speed ** 2 / 16) ** 2, lambda c=c: c.brake(8.))
    world.when(lambda w: w.seconds > t, stop)
def rear_ended(world, rng):
    """The driver behind does not look and runs into the back of the ego. The car ahead of the ego makes it slow down."""
    c = _try(world, lambda d: world.car(ahead=-d, speed=world.ego.speed + 3, kind=str(rng.choice(("sedan", "suv", "van", "hatch", "minitruck"))), change_lanes=False, briskness=1.5, ignore_lights=1., ignore_signs=1.), rng.uniform(14, 24, 6))
    if c is None: return
    world.when(lambda w: w.seconds > .1, lambda: c.tune(ignore_cars=1.)); hard_brake(world, rng)
    world.when(lambda w: -c.ahead < 25 and w.ego.speed < 14, lambda: c.tune(max_speed=max(world.ego.speed + rng.uniform(4, 8), 6.), braking=1.))
def sideswiped(world, rng):
    """A car in the next lane drifts over and scrapes along the side of the ego."""
    for side in (1, -1):
        c = _try(world, lambda d: world.car(ahead=-d, lane=side, speed=world.ego.speed + 1.5, change_lanes=False, briskness=1.4, ignore_cars=1., ignore_lights=1.), rng.uniform(5, 14, 6))
        if c: world.when(lambda w: abs(c.ahead) < 2.5, lambda: c.tune(offset=-side * 2.6, max_speed=max(world.ego.speed + .3, 3.))); return
def wrong_side(world, rng):
    """An oncoming car comes over the centre line and towards the ego."""
    e = world.ego; far = rng.uniform(45, 80, 6)
    def make(d):
        for left in (3.5, 7., 10.5):
            c = world.car(at=world.point(d, left), yaw=e.yaw + math.pi, speed=9., change_lanes=False)
            if math.cos(c.yaw - e.yaw) < -.9 and c.left > 1.5: return c
            c.release()
        raise ValueError
    c = _try(world, make, far); late = rng.uniform(1.6, 2.6)
    if c: world.when(lambda w: c.seconds_away < late, lambda: c.tune(offset=min(c.left, 5.), ignore_cars=1.))
def t_boned(world, rng):
    """At a junction a car on the other road runs the red light and hits the ego."""
    first = int(rng.choice((-1, 1))); kind = str(rng.choice(("sedan", "suv", "van", "pickup"))); aim = rng.uniform(-1.2, 1.2); state = {}
    def stop_line(w):
        # The ego has a green light: it is too close to stop, or it waited and has just set off.
        v = w.ego.speed; state["low"] = v if v < 1. else state.get("low", 9.) if v < 3. else 9.
        if "c" in state or w.seconds < state.get("rest", 0.) or w.env._ego[w.index, 9] > 1 or not (v > 5 or (v > 1.2 and state["low"] < 1.)): return False   # 9: its light, 2 yellow and 3 red
        x = [float(p["points"][:, 0].mean()) for p in w.env.lanes(w.index, 50.) if p["kind"] == "stop" and abs(p["points"][:, 1].mean()) < 2 and (5 < p["points"][:, 0].mean() < max(7., v * v / 5.2 + 1.) if v > 5 else 0 < p["points"][:, 0].mean() < 6)]
        if x: state["d"] = min(x)
        return bool(x)
    def soon(way):
        # Seconds until the ego has gone so far, at its speed or speeding up from a stand.
        v = world.ego.speed; return way / v if v > 7 else min((math.sqrt(v * v + 3.6 * way) - v) / 1.8, way / max(v, .1))
    def come():
        # On a real lane of the crossing road, far enough away to arrive together with the ego, and with nobody in between.
        w = world; e = w.ego
        for side in (first, -first):
            yaw = e.yaw - side * math.pi / 2
            for more in np.arange(3., 27., 1.5):
                d = state["d"] + more; far = float(np.clip(soon(d) * 11., 20., 45.))
                try: c = w.car(at=w.point(d, side * far), yaw=yaw, speed=11., kind=kind, change_lanes=False, ignore_lights=1., ignore_signs=1.)
                except ValueError: continue
                cross, away = c.ahead, abs(c.left)
                clear = all(o.number == c.number or abs(o.ahead - cross) > 2.4 or not -4 < o.left * side < away + 9 for o in w.cars())
                if not clear or cross < state["d"] + 3 or math.cos(c.yaw - yaw) < .97 or away < 15: c.release(); continue
                try: c.drive_to(*w.point(cross, -side * 60.))
                except ValueError: pass
                state.update(c=c, at=w.point(cross), yaw=yaw, v=11.); c.tune(ignore_cars=1.); return
        state["rest"] = w.seconds + 4.   # no room at this junction; the next one will do
    def coming(w):
        c = state.get("c")
        if c is None or state.get("done"): return False
        if int(c.state) & WRECK: return False
        h = w.size / 2; e = w.ego; to = lambda q, yaw: sum(((a - b + h) % (2 * h) - h) * f for a, b, f in zip(state["at"], (q.x, q.y), (math.cos(yaw), math.sin(yaw))))
        state["ego"], state["car"] = to(e, e.yaw), to(c, state["yaw"])
        if state["car"] < -2.5 or state["ego"] < -4.: state["done"] = True; c.tune(ignore_cars=0.); return False
        return True
    def hurry():
        # Its driver looks elsewhere: the speed, not the way, makes the two meet.
        t = soon(max(state["ego"] + aim, .3)); want = min(max(state["car"] / t, 7.), 16.); state["v"] += max(-.15, min(.15, want - state["v"])); c = state["c"]; c.tune(max_speed=state["v"], briskness=2.); c.set_speed(state["v"])
    world.when(stop_line, come, again=True); world.when(coming, hurry, again=True)
def traffic_jam(world, rng):
    """Cars bumper to bumper that stop and crawl on."""
    cars = []
    for lane in (0, 1, -1):
        d = rng.uniform(9, 16)
        for _ in range(9):
            c = _try(world, lambda x: world.car(ahead=x, lane=lane, speed=1., kind=str(rng.choice(KINDS[:-7], p=_USUAL)), change_lanes=False, max_speed=rng.uniform(1.5, 3), room=1.5, gap=.8), (d, d + 3))
            if c is None: break
            cars.append(c); d = c.ahead + rng.uniform(6.5, 9)
    t = [world.seconds + rng.uniform(2, 6)]; go = [True]
    def pulse(): go[0] = not go[0]; t[0] = world.seconds + rng.uniform(3, 8); [c.tune(max_speed=float(rng.uniform(1.5, 4)) if go[0] else 0.) for c in cars]
    world.when(lambda w: w.seconds > t[0], pulse, again=True)
_LARGE = ("truck", "bus", "school", "box", "parcel", "coach", "flatbed", "tipper", "garbage", "tanker", "fire"); _RARE = ("minibus", "police", "micro", "retro", "classic", "cab", "singlecab", "longbed", "longsuv", "trail", "highroof", "shuttle", "ambulance")
_USUAL = np.array([.1 if k in _LARGE else .25 if k in _RARE else 1. for k in KINDS[:-7]]); _USUAL /= _USUAL.sum()
def black_ice(world, rng):
    """A slippery patch on the ego's lane, with a car standing behind it. Needs tyres=True."""
    d = rng.uniform(30, 60); world.slippery(world.point(d), radius=float(rng.uniform(4, 9)), grip=float(rng.uniform(.08, .25))); _try(world, lambda x: world.car(ahead=d + x, max_speed=0.), rng.uniform(20, 40, 4))
def red_light_runner(world, rng):
    """Three cars nearby take no notice of red lights."""
    for c in sorted(world.cars(), key=lambda c: c.distance)[:3]: c.tune(ignore_lights=1.)
SURPRISES = (hard_brake, sudden_stop, cut_in, person_steps_out, child_runs_out, children_play, person_falls, cyclist_falls, cyclist_swerves, broken_down, black_ice, red_light_runner, traffic_jam)
ACCIDENTS = (pile_up, rear_ended, sideswiped, wrong_side, t_boned)   # others hit the ego, or each other
ALL = SURPRISES + ACCIDENTS
def pick(*scenarios):
    """One of these at random for every episode."""
    s = scenarios or ALL
    def picked(world, rng): one = s[int(rng.integers(len(s)))]; one(world, rng); world.story = getattr(one, "__name__", None)
    return picked

class Score:
    """Judges a drive: share of the route driven, divided by 1 + the sum of what went wrong. Call `add(flags, progress)` after every step."""
    COST = dict(person=1.0, vehicle=.7, static=.6, red_light=.4)
    def __init__(self, metres): self.metres = metres; self.driven = 0.; self.events = dict.fromkeys(self.COST, 0); self.off_road = 0.; self._last = 0
    def add(self, flags, progress):
        flags = int(flags); new = flags & ~self._last; self._last = flags; self.driven += float(progress)
        if flags & 8: self.off_road += float(progress)
        for n, bit in (("vehicle", 1), ("person", 2), ("static", 4), ("red_light", 16)): self.events[n] += bool(new & bit)
    @property
    def value(self): done = min(max(self.driven, 0.) / self.metres, 1.) * (1. - min(max(self.off_road, 0.) / max(self.driven, 1e-6), 1.)); return 100. * done / (1. + sum(self.COST[n] * k for n, k in self.events.items()))

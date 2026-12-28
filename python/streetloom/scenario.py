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

KINDS = ("sedan", "coupe", "hatch", "wagon", "suv", "mini", "taxi", "pickup", "van", "minibus", "truck", "bus")
FIELDS = ("kind", "id", "x", "y", "z", "yaw", "slope", "bank", "speed", "acceleration", "length", "width", "height", "type", "lamps", "state", "lane", "s", "lateral", "extra")
BRAKE_LAMP, LEFT_LAMP, RIGHT_LAMP = 1, 2, 4; PLACED, OFF_LANE, WRECK, CHANGING = 1, 2, 4, 8
_PLACE, _AHEAD, _HIDE, _RELEASE, _WILL, _LANE, _SPEED, _POSE, _PERSON, _WALK, _ROUTE, _PATCH, _CLEAR, _TIME, _LOOK = range(15)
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
    def put(self, x, y, yaw, speed=0.): """Anywhere, off the lanes. It goes straight on at `speed`; call this on every step to lead it along a path of your own."""; return self._order(_POSE, x, y, yaw, speed)

class Person(Actor):
    def walk(self, pace=1.4, to=None): """Walks on, or with `to` straight to a new place. Pace 0 stops."""; return self._order(_WALK, pace, *(to or ()))

class World:
    def __init__(self, env, index): self.env, self.index = env, index; self._rows = 1 + env._cars + env._people; self._a = np.zeros((self._rows, len(FIELDS))); self._about = np.zeros(6); self._triggers = []; self._stale = True; self.ego = Ego(self, 0)
    def _begin(self): self._triggers = []; self._stale = True
    def _tick(self):
        self._stale = True
        if self._triggers:
            fired = [t for t in self._triggers if t[0](self)]; self._triggers = [t for t in self._triggers if t not in fired or t[2]]
            for _, act, _ in fired: act()
        self._stale = True
    def _read(self):
        if self._stale: self.env._ok(self.env._lib.ls_actors(self.env._h, self.index, self._a.ctypes.data, self._rows, self._about.ctypes.data)); self._stale = False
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
    def person(self, start, to=None, pace=0., who=None): """Someone who walks from `start` to `to`. With pace 0 they stand until `walk` is called."""; return self._new(Person, _PERSON, 0, *start, *(to or start), pace, who)
    def slippery(self, at, radius=5., grip=.15): """A round patch with its own grip: 1 dry asphalt, 0.7 wet, 0.3 snow, 0.1 ice. Needs tyres=True."""; self.env.order(self.index, _PATCH, 0, *at, radius, grip)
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
def cut_in(world, rng):
    """A car overtakes in the next lane and moves over just in front."""
    for side in (1, -1):
        c = _try(world, lambda d: world.car(ahead=-d, lane=side, speed=world.ego.speed + 3, change_lanes=False, briskness=1.3), rng.uniform(6, 16, 4))
        if c: gap = rng.uniform(8, 16); world.when(lambda w: c.ahead > gap, lambda: c.change_lane(-side, warn=float(rng.uniform(0, 1)))); return
def person_steps_out(world, rng):
    """Someone stands at the kerb and walks into the road when the ego is close."""
    d, side, pace, late = rng.uniform(25, 60), rng.choice((-1, 1)), rng.uniform(1.2, 2.5), rng.uniform(1.5, 3.5); far = 6. if side < 0 else 10.
    a, b = world.point(d, side * far), world.point(d, -side * 10.); p = world.person(a, b); world.when(lambda w: p.seconds_away < late, lambda: p.walk(pace))
def broken_down(world, rng):
    """A car stands in the ego's lane."""
    _try(world, lambda d: world.car(ahead=d, speed=0., max_speed=0., kind=str(rng.choice(("sedan", "van", "truck")))), rng.uniform(40, 90, 6))
def black_ice(world, rng):
    """A slippery patch on the ego's lane, with a car standing behind it. Needs tyres=True."""
    d = rng.uniform(30, 60); world.slippery(world.point(d), radius=float(rng.uniform(4, 9)), grip=float(rng.uniform(.08, .25))); _try(world, lambda x: world.car(ahead=d + x, max_speed=0.), rng.uniform(20, 40, 4))
def red_light_runner(world, rng):
    """Three cars nearby take no notice of red lights."""
    for c in sorted(world.cars(), key=lambda c: c.distance)[:3]: c.tune(ignore_lights=1.)
ALL = (hard_brake, cut_in, person_steps_out, broken_down, black_ice, red_light_runner)
def pick(*scenarios):
    """One of these at random for every episode."""
    s = scenarios or ALL; return lambda world, rng: s[int(rng.integers(len(s)))](world, rng)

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

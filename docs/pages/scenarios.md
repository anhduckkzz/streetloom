title: Scenarios
description: Surprises and accidents that rarely happen on their own: 18 ready-made ones, and a small language for yours.

```python
import streetloom
from streetloom import scenario

env = streetloom.make(scenario="child_runs_out", cameras=None, device="cpu")
env.reset(seed=0); env.close()

env = streetloom.make(scenario=["cut_in", "pile_up"], cameras=None, device="cpu")   # each start draws one of these
env.reset(seed=0)
env.world(0).story                                                                  # which one it was
env.close()
```

`"all"` draws from every one, `"surprises"` and `"accidents"` from one group.

![child_runs_out: a child runs out from behind a parked van.](child-runs-out.webp)

::: auto scenarios

![wrong_side: somebody comes towards us in our lane.](s_wrong_side.webp)

A scenario sets the scene. Whether it comes to a collision depends on how the car is driven. People who are hit fall and stay down, and bicycles and motorbikes throw their rider off.

## Write one

A scenario is a function of a world and a random generator, called whenever a world starts. Draw every random number from `rng`, so that the same seed gives the same story.

```python
def cut_in_and_brake(world, rng):
    try: car = world.car(ahead=-12, lane=1, speed=11, kind="suv")       # behind, one lane to the left
    except ValueError: return                                           # this street has only one lane
    world.when(lambda w: car.ahead > 8 + 4 * rng.random(), lambda: car.change_lane(-1))
    world.when(lambda w: car.ahead > 18, lambda: car.brake(6))

env = streetloom.make(scenario=cut_in_and_brake, cameras=None, device="cpu")
env.reset(seed=1)
for _ in range(100): env.step()
env.close()
```

### Placing

| Call | What it does |
|---|---|
| `world.car(ahead, lane, speed, kind)` | a vehicle on a lane, relative to your car. Lane 1 is one to the left |
| `world.car(at=(x, y), yaw=...)` | a vehicle at a place on the map |
| `world.person(start, to, pace, who)` | somebody who walks from one place to another; `who="child"` |
| `world.point(ahead, left)` | a place relative to your car |
| `world.slippery(at, radius, grip)` | a patch of ice, oil or snow |
| `world.clear()` | removes all others |

### Acting

`world.when(condition, action)` asks before every step and acts once. Cars can `brake`, `go_on`, `change_lane`, `drive_to`, be `tune`d, `put` anywhere, and whoever rides on two wheels can `fall`. People can `walk` and `fall`. The [API](api#worlds-and-actors) lists all.

### Asking

Every actor has `ahead`, `left`, `distance`, `seconds_away`, `speed`, `x`, `y` and `yaw`. `world.seconds` is the time since the start.

## Give it a name

With `@streetloom.plugins.scenario` it can be used [by name](plugins) everywhere, also by assistants through MCP.

## Judge a driver

`scenario.Score` gives 0 to 100 points: the share of the way that was driven, divided by one plus the price of what went wrong. Hitting a person costs 1, a vehicle 0.7, an object 0.6, a red light 0.4.

```python
import numpy as np

with streetloom.make(scenario="hard_brake", cameras=None, device="cpu", auto_reset=False) as env:
    env.reset(seed=2); score = scenario.Score(metres=60)
    for _ in range(100):
        *_, info = env.step()
        score.add(info["flags"][0], info["ego_before_reset"][0, 11])
    print(score.value, score.events)
```


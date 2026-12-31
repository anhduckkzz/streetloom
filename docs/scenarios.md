# Scenarios

> Surprises and accidents that rarely happen on their own: 18 ready-made ones, and a small language for yours.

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

Surprises Name What happens hard_brake The car ahead brakes hard for no visible reason, and goes on later. sudden_stop The car ahead stops as hard as it can, from a short distance. cut_in A car overtakes in the next lane and moves over just in front. person_steps_out Someone stands at the kerb and walks into the road when the ego is close. child_runs_out A child runs into the road from behind a parked van. children_play Children on the pavement; one runs across, the next follows a moment later. person_falls Someone crosses in good time, stumbles in the middle of the lane and lies there for a while. cyclist_falls A cyclist on the right of the lane goes down just before the car gets there. cyclist_swerves A cyclist rides on the right of the lane and suddenly swings out to the left. broken_down A car stands in the ego's lane. black_ice A slippery patch on the ego's lane, with a car standing behind it. Needs tyres=True. red_light_runner Three cars nearby take no notice of red lights. traffic_jam Cars bumper to bumper that stop and crawl on. Accidents Name What happens pile_up A chain accident: the first of a row of cars stops dead, and the ones behind it see it too late. rear_ended The driver behind does not look and runs into the back of the ego. The car ahead of the ego makes it slow down. sideswiped A car in the next lane drifts over and scrapes along the side of the ego. wrong_side An oncoming car comes over the centre line and towards the ego. t_boned At a junction a car on the other road runs the red light and hits the ego.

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


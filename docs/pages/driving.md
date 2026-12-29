title: The car you drive
description: Actions, tyres, engine, and the driver that takes over when you give no action.

## Actions

`[acceleration, steering]`, each from -1 to 1.

| | -1 | 0 | 1 |
|---|---|---|---|
| Acceleration | full brake | roll | full throttle |
| Steering | full right | straight | full left |

Actions may be a list, a numpy array or a tensor of shape `(worlds, 2)`. One row is used for all worlds.

## The built-in driver

`env.step()` without an action lets it drive: it follows the route, keeps to the rules and reacts to others. It is a good partner for collecting data and a baseline to beat. It is not perfect, and some [scenarios](scenarios) are made so that nobody can avoid them.

## Tyres

By default the car has an engine with gears, weight that shifts, stability control, and tyres that slide when asked for too much. `tyres=False` replaces this by a simple model that always follows its wheels: easier to learn, less real.

The grip under the car is `grip` in `obs["ego"]`: 1 on dry asphalt, about 0.7 when wet. A patch of ice:

```python
import streetloom

def ice(world, rng):
    world.slippery(world.point(25), radius=8, grip=0.1)

with streetloom.make(scenario=ice, cameras=None, device="cpu") as env:
    env.reset(seed=0)
    for _ in range(60): obs, *_ = env.step([[0.5, 0.0]])
```

## Route

A route is planned ahead, and drawn again when it runs out. `obs["route"]` has its next 20 points. To send the car somewhere:

```python
with streetloom.make(map="hills", cameras=None, device="cpu") as env:
    env.reset(seed=0)
    world = env.world(0); goal = world.cars()[5]     # any place on a road will do, here that of another car
    world.ego.drive_to(goal.x, goal.y)
    env.step()
```

## When an episode ends

`terminated` after a crash, off the road or off the route; `truncated` after `max_steps` or where the map ends. Running a red light is reported and costs reward, and the episode goes on. See [flags](observations#flags).

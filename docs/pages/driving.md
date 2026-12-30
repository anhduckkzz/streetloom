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

When you drive, the car is worked out 500 times a second:

- **Each wheel turns on its own**, between engine, brake and road. What it slips lengthwise and sideways gives its force, with one limit for both.
- **The body rides on four springs** with dampers and anti-roll bars. Weight moves forward under braking and outward in bends, and a wheel without weight has no grip.
- **Each wheel has the grip of the ground under it.** Gravel holds about 70 % of what asphalt does, grass about 55 %, and both shake the car. In heavy rain, fast tyres start to swim.
- **Brakes that do not lock, traction control and stability control** act on slip, as in a real car. `driver_aids=False` switches them off: wheels lock and spin, and the car can turn round.

`tyres=False` replaces all this by a simple model that always follows its wheels: easier to learn, less real. The built-in driver uses the simple one too.

The grip under the car is `grip` in `obs["ego"]`: 1 on dry asphalt, about 0.7 when wet. A patch of ice:

```python
import streetloom

def ice(world, rng):
    world.slippery(world.point(25), radius=8, grip=0.1)

with streetloom.make(scenario=ice, cameras=None, device="cpu") as env:
    env.reset(seed=0)
    for _ in range(60): obs, *_ = env.step([[0.5, 0.0]])
```

What the wheels do can be read at any time:

```python
with streetloom.make(driver_aids=False, cameras=None, device="cpu") as env:
    env.reset(seed=0); env.world(0).ego.set_speed(20)
    for _ in range(10): env.step([[-1.0, 0.0]])          # full brake
    wheels = streetloom.sensors.readings(env)
    print(wheels["speed"], wheels["load"])               # m/s and newtons: front left, front right, rear left, rear right
```

For the same with the errors of real parts, see [Motion and position](vehicle-sensors).

## After a crash

Cars that are hit slide and spin until friction stops them. On asphalt a car stays on its wheels, however fast it slides. Where the wheels dig in, at a kerb or in soil, it rolls over, and a lorry does so on asphalt too. It comes to rest on its wheels, its side or its roof, and its boxes and labels turn with it.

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

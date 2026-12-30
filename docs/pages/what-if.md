title: What if
description: Stop at a moment, go on from it in several ways, and compare how each one ends.

A drive usually happens once. Here you can keep the present of a world, with its traffic, lights, weather and whatever a scenario has planned, and continue from it as often as you like.

![One moment, continued in four ways. The silver car swerves in and brakes. Braking at once or changing lane avoids it, braking 0.7 s later does not.](what_if.webp)

## Compare ways to go on

```python
import streetloom

env = streetloom.make(worlds=4, scenario="child_runs_out", cameras=None, device="cpu", auto_reset=False)
env.reset(seed=3)
for _ in range(60): env.step()

for way in env.what_if({
    "brake": (-1, 0),                       # throttle and steering, held
    "swerve": [(0, .15)] * 10 + [(0, 0)],   # one pair for each step, the last one is held
    "policy": lambda obs: [[.2, 0]],        # any function of the observations
    "as usual": None,                       # the built-in driver
}, seconds=4):
    print(way, way.crashed, way.closest)
```

Each result is an `Outcome`: whether and when it crashed, how far it got, how close it came to anybody, the path, and with `images=True` the pictures. As many options run side by side as there are worlds, the rest follow in turn. Afterwards every world is where it was, as if you had never asked.

## Keep a moment and return to it

```python
now = env.save(0)                           # the present of world 0
for _ in range(40): env.step()
obs = env.restore(now)                      # back again
obs = env.restore(now, worlds=[1, 2, 3])    # or into other worlds

obs = env.branch(0)                         # all worlds go on from the present of world 0
```

A moment takes about 50 kB of memory and is freed when nothing refers to it any more.

## What it is good for

- Planning: try candidate actions in the real simulator before taking one.
- Training from the hard part: start episodes a second before the crash and not a minute.
- Counterfactual data: the same picture with several futures, and a label for each.
- Finding out whether a crash could have been avoided, and until when. [The search for failures](find-failures) does this for you.

## How exact it is

- A restored world repeats itself exactly, in numbers and in pictures.
- Worlds that continue from the same moment with the same actions stay exactly the same in all numbers of the simulation. Their pictures may differ in a few of a thousand pixels, at edges, and LiDAR points by hundredths of a millimetre, because each world is computed in a place of its own.
- Triggers that a scenario has set with `when` are copied with the variables they use. Global variables of your module are not copied, all worlds share them.
- A policy with a memory of its own, such as a recurrent network, has to store and restore that itself.
- [Neural rendering](neural-rendering) smooths over time and starts anew after `restore`.

It also works over a [remote connection](remote), where `what_if` takes numbers but no functions, in [recordings](recording), and for [AI assistants](mcp) with the tools `what_if`, `remember` and `go_back`.

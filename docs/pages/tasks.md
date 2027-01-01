title: Tasks and scores
description: Goals with a time limit and a score, to try policies, planners and language model agents on the same footing.

A task starts a world, says what to achieve, and judges. Anything that drives can be tried on it: a function from observations to actions, or an agent that calls [tools](agents).

```python
import streetloom

results = streetloom.tasks.evaluate(tasks=["turn_left", "red_light", "cut_in"], seeds=2, vehicles=20)    # the built-in driver
print(results)
```

```python
def policy(obs): return [[0.2, float(-0.1 * obs["ego"][0, 6])]]                 # throttle and steering

def agent(session):                                                             # one try at one task
    if session.task_status()["name"] == "change_lane": session.command("ego", "lane_left")
    while session.task_status()["state"] == "running": session.drive(seconds=2)

print(streetloom.tasks.evaluate(policy, tasks="turn_right", seeds=1))
print(streetloom.tasks.evaluate(agent=agent, tasks="change_lane", seeds=2, cameras=None))
```

From the shell, with the results in a file:

```bash
streetloom task all --policy my_driver:policy --seeds 5 --out results.json
```

An assistant uses `start_task`, then drives with any tool, and reads `task_status`.

## Tasks

::: auto tasks

The built-in driver reads the destination from its route, so it can do the first ones. Nobody tells it about `change_lane` and `stop_at_point`, and it fails them.

## Score

Hitting something, leaving the road and leaving the route end a task at once, and so does the time limit. A task that is not achieved gets 0. One that is achieved gets 100, divided by 1 plus 0.4 for each red light that was run. `results.score` is the mean, `results.achieved` the share achieved, and `results.rows` holds each try with its seed and the reason why it failed.

## A task of your own

```python
from streetloom import plugins, tasks

def setup(session, run): session.place("truck", ahead=35, name="truck"); session.command("truck", "speed", 3)
def check(session, run): return session.actor("truck").ahead < -10        # True: achieved. A text: failed, and why

plugins.register("task", "pass_the_truck", tasks.Task("Get past the slow truck ahead.", check, setup, seconds=60, start=dict(map="city", vehicles=10)))
print(tasks.evaluate(tasks="pass_the_truck", seeds=1))
```

`run.memo` is a dict that lasts for one try. Tasks are [plugins](plugins), so they have a name everywhere.

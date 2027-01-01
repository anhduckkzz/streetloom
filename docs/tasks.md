# Tasks and scores

> Goals with a time limit and a score, to try policies, planners and language model agents on the same footing.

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

Name Goal Seconds reach_destination Drive to the destination, some 350 metres along the road, in ordinary traffic. status tells where it is. 150 turn_left Turn left at the next junction. 60 turn_right Turn right at the next junction. 60 red_light The traffic light ahead is red. Stop at most 9 metres before the line, wait until it turns green, then cross the junction. 60 change_lane Move to the lane on the left and stay near its middle. 20 stop_at_point Come to a stand within 2 metres of the point that was 50 metres straight ahead at the start. 40 hard_brake Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: The car ahead brakes hard for no visible reason, and goes on later. 30 sudden_stop Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: The car ahead stops as hard as it can, from a short distance. 30 cut_in Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: A car overtakes in the next lane and moves over just in front. 30 person_steps_out Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: Someone stands at the kerb and walks into the road when the ego is close. 30 child_runs_out Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: A child runs into the road from behind a parked van. 30 children_play Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: Children on the pavement; one runs across, the next follows a moment later. 30 person_falls Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: Someone crosses in good time, stumbles in the middle of the lane and lies there for a while. 30 cyclist_falls Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: A cyclist on the right of the lane goes down just before the car gets there. 30 cyclist_swerves Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: A cyclist rides on the right of the lane and suddenly swings out to the left. 30 broken_down Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: A car stands in the ego's lane. 30 black_ice Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: A slippery patch on the ego's lane, with a car standing behind it. Needs tyres=True. 30 red_light_runner Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: Three cars nearby take no notice of red lights. 30 traffic_jam Drive on for 25 seconds without a crash, at least 10 metres; stop where the road is blocked. What happens: Cars bumper to bumper that stop and crawl on. 30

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

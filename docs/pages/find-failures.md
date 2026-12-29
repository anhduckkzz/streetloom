title: Find failures
description: Lets the simulator look for the situations in which your driver crashes, and tells how late each crash could still have been avoided.

A good driver crashes rarely, so waiting for it takes long. `search` tries hundreds of situations at once, looks at which came closest to a crash, changes those a little and tries again.

```python
from streetloom.search import search

def policy(obs):                                  # as for env.step: (worlds, 2), throttle and steering
    speed = obs["ego"][:, 3:4]
    return (6 - speed) * [[.5, 0]]                # goes straight on at 6 m/s, whatever comes

report = search(policy, "surprises", tries=60, worlds=16, seconds=8)
print(report)
```

```text
76 crashes in 600 tries; by chance 16 in 318
  child_runs_out       14 in 30
  person_steps_out     20 in 49
  black_ice             8 in 45
  ...
0. child_runs_out (seed 1091057060, clear): hit_person after 4.60 s at 30 km/h; braking 1.0 s before still avoids it
1. child_runs_out (seed 177501036, clear): hit_person after 5.80 s at 30 km/h; swerving hard left 0.8 s before still avoids it
```

This is from `examples/find_failures.py`, a driver that brakes only for people who are already in its way.

## Without code

```bash
streetloom search --policy my_driver:policy --tries 1000 --weather random --out failures
streetloom replay failures/report.json 0 worst.mp4 --policy my_driver:policy
```

The first writes the report and films the three worst crashes.

## Look at a failure

```python
if report.failures:
    worst = report.failures[0]
    for env, obs, flags in report.replay(worst, policy, width=320, height=180): pass          # step by step, with any sensors

    env = report.before(worst, policy, seconds=1.5, cameras=None)                             # stands 1.5 s before the crash
    print(env.what_if({"brake": (-1, 0), "as usual": None}, seconds=3))
    env.close()
report.save("report.json")                                                                    # and Report.load
```

A failure holds the scenario, the seed, the weather and the numbers that the scenario drew. That is all it takes to play it again, in the same version of Streetloom and with a policy that gives the same answers.

## Read the report

- **By chance** counts only the tries that were drawn at random. Use this to say how often a driver crashes. The others were aimed at its weak spots, so the total says nothing about how good it is.
- **Failures** come with the hardest first, at most three of each kind.
- **Avoidable** is measured: the crash is driven again, and from moments ever closer to it, a quarter of a second apart, nine simple manoeuvres are tried. "No way out found" means that none of these worked within the last four seconds; a better manoeuvre may exist.

## Settings that matter

- `scenarios`: `"surprises"` can be mastered by a good driver. In `"accidents"` others drive into the car, which is often nobody's fault but theirs. A list of names works too, also with your own [scenarios](plugins).
- `aimed`: the share of tries that follow up on earlier ones, half by default. In our tests with two simple drivers this found about twice as many crashes as chance alone in the same number of tries, but not more kinds of crashes. Use 0 for the widest view.
- `cameras` or `rig`: gives the policy pictures. Without them it gets numbers only, and 600 tries of 12 seconds take about 15 seconds on an RTX 4060 Laptop.

The search knows the situations that the scenarios can produce. It cannot find what no scenario describes, and a driver that passes here has not been shown to be safe on a road.

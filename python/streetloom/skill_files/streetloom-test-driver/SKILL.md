---
name: streetloom-test-driver
description: Test a driving policy, planner or agent in Streetloom and report where and why it fails. Use when asked to evaluate, benchmark or find failures of something that drives.
---

# Test a driver

A policy is a function `policy(obs)` that returns throttle and steering, `(worlds, 2)`, each from -1 to 1. An agent is a function `agent(session)` that calls tools.

## 1. Tasks with a goal

```python
import streetloom
results = streetloom.tasks.evaluate(policy, seeds=5)          # every task, five seeds
print(results); results.save("results.json")
```

`streetloom task all --policy my_module:policy --seeds 5` does the same. Run the built-in driver (`policy=None`) too: it shows which tasks are hard. It is not told the goal of `change_lane` and `stop_at_point`, so it fails those.

## 2. Situations that make it crash

```python
report = streetloom.search.search(policy, "surprises", tries=500, seconds=12)
print(report)
```

`by_chance` says how often it crashes; the total does not, because the search aims for crashes. Each failure holds seed, scenario and drawn numbers, so it can be played again. `avoidable` is the last moment at which a simple manoeuvre still helped: with a value, the driver is at fault; with None, perhaps nobody could have helped.

## 3. Explain one failure

```python
env = report.before(report.failures[0], policy, seconds=1.5)
for o in env.what_if({"brake": (-1, 0), "left": (-.3, .3), "policy": policy}, seconds=3): print(o)
env.close()
```

## Report honestly

Give tries and crashes, not only a rate. Name seed and scenario of each failure. Say that these are simulated situations and which limits apply (docs, page Limits).

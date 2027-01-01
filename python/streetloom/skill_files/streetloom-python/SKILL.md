---
name: streetloom-python
description: Write Python programs against Streetloom - reinforcement learning loops, perception pipelines, planners, agents with function calling. Use when code should call the simulator directly.
---

# Use it from Python

```python
import streetloom
env = streetloom.make(worlds=8, map="region", cameras="front", width=640, height=360, device="cuda")   # device="cpu" gives numpy
obs = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(actions)      # (worlds, 2): throttle, steering; None: the built-in driver
```

- Batch with `worlds`, do not start many simulators. Numbers only (`cameras=None`) run thousands of steps a second.
- Pictures in `obs` are overwritten by the next step: copy what you keep.
- `env.world(i)` gives actors, orders and lights of one world; `env.map` the lanes; `env.save()`, `restore`, `what_if` branch in time.
- A planner that gives points instead of pedals: `streetloom.pilot.track(points, obs["ego"], speed=8)` or `dt=0.5` for timed points.

## Function calling

```python
session = streetloom.tools.Session()                  # or Session(env): the model and your code share the world
tools = streetloom.tools.schemas("anthropic")         # "openai", "openai-responses", "mcp"
result = session.call(name, arguments)                # raises ValueError with a text to hand back to the model
```

`result` may hold `streetloom.tools.Picture` objects: `picture.jpeg()` for bytes, `streetloom.tools.to_json(result)` for plain JSON.

Ask the source, not your memory: `help(streetloom.make)`, `streetloom names`, `streetloom tools NAME`.

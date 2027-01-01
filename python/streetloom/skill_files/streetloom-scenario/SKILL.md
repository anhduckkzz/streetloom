---
name: streetloom-scenario
description: Build a traffic situation in Streetloom, such as a child running out, a cut-in or a light that changes, as tool calls or as a Python scenario. Use when asked to recreate, vary or stage a situation.
---

# Build a situation

Look first whether it exists: `options` lists scenarios, and `stage(scenario="cut_in")` sets one up around the car now.

## With tools

Place everybody, then give orders, all in one `batch`; nothing moves before time passes.

```json
{"calls": [
  {"tool": "start", "arguments": {"map": "region", "seed": 3, "vehicles": 20}},
  {"tool": "place", "arguments": {"kind": "van", "ahead": 30, "left": -3, "name": "van"}},
  {"tool": "place", "arguments": {"kind": "child", "ahead": 36, "left": -4, "name": "kid"}},
  {"tool": "command", "arguments": {"who": "van", "action": "brake"}},
  {"tool": "drive", "arguments": {"seconds": 1.5}},
  {"tool": "command", "arguments": {"who": "kid", "action": "walk", "value": 3, "ahead": 20, "left": 5}},
  {"tool": "drive", "arguments": {"seconds": 4, "until": ["crash"]}}
]}
```

`set_light(color="red")` sets the next light; `slippery`, `set_weather` and `wear_road_paint` change the road. Save the result with `history(save_as=...)`.

## In Python, to vary it

```python
from streetloom import plugins

@plugins.scenario
def child_behind_van(world, rng):
    d = rng.uniform(25, 45)                                   # draw every number from rng
    world.car(at=world.point(d, -3), kind="van", max_speed=0)
    kid = world.person(world.point(d + 6, -4), who="child")
    world.when(lambda w: kid.ahead < 18, lambda: kid.walk(3., world.point(kid.ahead, 5)))
```

It then works by name in `make(scenario=...)`, in configuration files and in the failure search, which varies the numbers it draws. Look at the whole run from outside (`look(view="above")`) and check that it makes sense before you use it.

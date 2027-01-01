title: Agents and function calling
description: Every ability of the simulator as a function with a name, a description and a JSON Schema, for language models, agents and programs in any language.

Streetloom is meant to be operated by programs. Everything a program may want to do in a running world is a *tool*: a function with a name, a text that says what it does, and a schema for its arguments. There is one list of them. The ways to reach it differ, the tools do not.

| From | How |
|---|---|
| Python | `streetloom.tools.Session()`, as methods or by name |
| The API of a language model | `streetloom.tools.schemas("anthropic")`, `"openai"` or `"openai-responses"` |
| An AI assistant | [MCP](mcp), `streetloom mcp` |
| Any language | [HTTP with OpenAPI](http-api), `streetloom api` |
| A shell script | `streetloom call drive seconds=2 speed=8` |

## A session

```python
import streetloom

s = streetloom.tools.Session()
s.start(map="region", seed=4, cameras="none")             # numbers only, which is fastest
s.place("bus", ahead=40, name="bus")
s.command("bus", "brake")
r = s.call("drive", {"seconds": 6, "until": ["stopped"]})    # the same as s.drive(6, until=["stopped"])
print(r["stopped_because"], r["car"]["speed"], r["nearby"][0])
```

Time stands still between calls. It passes only in `drive` and `follow_path`. The same seed and the same calls give the same result, however long the caller thinks in between.

Arguments are checked before anything happens. A mistake raises `ValueError` with a text that says what to do instead, so you can hand it back to a model as it is:

```python
try: s.call("drive", {"second": 2})
except ValueError as e: print(e)        # drive has no argument 'second'; did you mean 'seconds'?
```

## Levels of driving

Choose how much your program wants to decide. The levels mix freely within one drive.

| Level | Tool | Your program decides |
|---|---|---|
| Destination | `go_to` | a place, a lane, or a turn at the next junction |
| Manner | `set_driver` | top speed, gaps, caution, which rules the built-in driver ignores |
| Manoeuvre | `command("ego", "lane_left")` | when to change lanes, brake or go on |
| Path | `follow_path` | points ahead of the car; steering and pedals are worked out |
| Speed and steering | `drive(speed=5, steering=0.1)` | the curve, and how fast |
| Pedals | `drive(throttle=-1)` | everything |

```python
s.start(map="region", seed=4, cameras="none", vehicles=10)
turn = s.road()["junction"]["turns"][0]["turn"]           # what the lane allows
s.go_to(turn=turn)
s.set_driver(style="cautious")
print(s.drive(seconds=90, until=["arrived"])["stopped_because"])
s.follow_path([[10, 0], [20, 0.5], [30, 0.5]], speed=6)
```

In the batched interface the same is there for each world: `env.world(i).ego.tune(max_speed=8)`, `.change_lane(1)`, `.drive_to(x, y)`. For networks that predict where the car will be, `streetloom.pilot.track` turns points into actions:

```python
import numpy as np

env = streetloom.make(worlds=4, map="region", cameras=None, device="cpu")
obs = env.reset(seed=0)
points = np.stack([np.arange(1, 7) * 4., np.zeros(6)], 1)         # where to be after 0.5, 1, 1.5 ... seconds
for _ in range(20): obs, *_ = env.step(streetloom.pilot.track(points, obs["ego"], dt=0.5))
print(obs["ego"][:, 3])                                           # about 8 m/s
env.close()
```

## What happened, and to whom

Every call that lets time pass returns its events, and `events` returns all since the start. A crash names the other one, the speed of the impact and the side of the car that was hit.

```text
{"seconds": 11.05, "event": "hit_vehicle", "id": 10, "kind": "bus", "name": "bus", "impact_speed": 5.5, "side": "front"}
```

| Event | Meaning |
|---|---|
| `hit_vehicle`, `hit_person`, `hit_static` | the car ran into something, or was run into |
| `red_light`, `off_road`, `off_route` | as the [flags](observations) of the same name |
| `changed_lane` | to which side, whether the paint allowed it, whether into oncoming traffic |
| `left_lane` | the middle of the car crossed the edge of its lane |
| `arrived` | at the destination of `go_to` |
| `other_crashed`, `other_fell` | it happened to somebody else |

## Function calling

```python notest
import anthropic, base64, streetloom

client = anthropic.Anthropic(); s = streetloom.tools.Session(); tools = streetloom.tools.schemas("anthropic")
messages = [{"role": "user", "content": "Start the task turn_left and drive it yourself."}]
while True:
    reply = client.messages.create(model="claude-opus-5-6", max_tokens=4000, system=streetloom.tools.INSTRUCTIONS, tools=tools, messages=messages)
    messages.append({"role": "assistant", "content": reply.content}); results = []
    for block in reply.content:
        if block.type != "tool_use": continue
        try: answer = s.call(block.name, block.input); wrong = False
        except (ValueError, RuntimeError) as e: answer, wrong = str(e), True
        if isinstance(answer, streetloom.tools.Picture): content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(answer.jpeg()).decode()}}]
        else: content = str(streetloom.tools.to_json(answer))
        results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": wrong})
    if not results: break
    messages.append({"role": "user", "content": results})
```

`examples/agent.py` is this loop as a program. With `--url` it also talks to APIs in the style of OpenAI, such as OpenRouter or a model on your own machine. To spend fewer tokens offer only some groups, `schemas("anthropic", groups=["time", "see", "ego"])`, and let the model use `batch`.

## Share a world with your own code

A session can work in a simulator that your program has already. Your steps and the tools then act on the same world, which is a way to let an assistant look into a running experiment.

```python
env = streetloom.make(map="region", cameras=None, device="cpu", auto_reset=False)
env.reset(seed=1)
mine = streetloom.tools.Session(env)
mine.place("taxi", ahead=20)
for _ in range(20): env.step()
print(mine.describe(nearest=1)["nearby"])
env.close()
```

## Tools of your own

The docstring and the type hints are what a model reads. The tool is then in Python, MCP, HTTP and the schemas alike; put it into a [plugin](plugins) to have it everywhere.

```python
from streetloom.tools import tool

@tool("see", reads=True, seconds="how far to look ahead in time")
def time_to_collision(s, seconds: float = 5.0) -> dict:
    """Seconds until the car reaches whoever is ahead in its lane, if both keep their speed."""
    ahead = [a for a in s.find_actors(where="same_lane")["actors"] if a["ahead"] > 0]
    closing = s.describe(nearest=0)["car"]["speed"] - ahead[0]["speed"] if ahead else 0
    t = ahead[0]["ahead"] / closing if closing > 0 else None
    return dict(seconds=round(t, 1) if t and t < seconds else None)

s.start(cameras="none"); print(s.call("time_to_collision"))
s.close()
```

## Repeat a session

`history` returns all calls that changed something, in the form that `batch` takes. Running them again repeats the session exactly.

```bash
streetloom call --file streetloom_data/run.json
```

## Guides for coding agents

`streetloom skills install .claude/skills` copies short guides, in the `SKILL.md` format, to where your coding agent looks for them: operating the simulator, testing a driver, datasets, scenarios and the Python interface. The MCP server offers the same as resources. This documentation is also there as plain text for models: [llms.txt](https://anhduckkzz.github.io/streetloom/llms.txt) and [llms-full.txt](https://anhduckkzz.github.io/streetloom/llms-full.txt).

## All tools

::: auto tools

# Agents and function calling

> Every ability of the simulator as a function with a name, a description and a JSON Schema, for language models, agents and programs in any language.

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

Start, stop and look up names Group world . options The names to choose from: maps, weather, scenarios, tasks, sensor rigs, vehicles, dataset formats. Changes nothing. start Starts a new world and ends the one before. Argument Type Unless given Meaning map string "city" a name from options , or the path of an .xodr or .osm file weather string "clear" scenario string a surprise or accident to set up; empty for ordinary traffic seed integer 0 cameras string "front" front, surround (6 cameras), or none for numbers only, which is fastest; one of front , surround , none rig string the sensors of a known dataset instead of cameras vehicles integer 60 0 to 200 pedestrians integer 60 0 to 200 width integer 960 64 to 1920 height integer 540 64 to 1200 status Whether a world is running, how it was started, the seconds since, remembered moments, names given, the destination and the task. Changes nothing. stop Ends the running world and frees the GPU. batch Runs many tools one after the other in a single call, at most 200, and returns the result or the error of each. Time only passes in those that let it pass, so everything before is there at once. Argument Type Unless given Meaning calls list of object needed such as [{"tool": "place", "arguments": {"kind": "bus", "ahead": 40}}, {"tool": "drive", "arguments": {"seconds": 2}}] stop_at_error boolean true leave out the rest after a mistake history All calls since the start that changed something, in a form that batch takes: running them again repeats the whole session exactly. Changes nothing. Argument Type Unless given Meaning save_as string also write them to this file, for streetloom call --file Let time pass, go back, compare futures Group time . drive Lets time pass, and stops early at a crash. With throttle , speed or steering you drive and they are held; without them the built-in driver does, as go_to and set_driver told it. Returns what happened and the new situation. Argument Type Unless given Meaning seconds number 1.0 up to 120 throttle number -1 full brake to 1 full throttle steering number -1 right to 1 left speed number hold this speed in m/s; the pedals are worked for you reverse boolean false drive backwards, up to 4 m/s: throttle and speed then push backwards. The car stops first to change until list of string stop early at one of these: "stopped", "moving", "crash", "arrived", "any_event", or the name of an event, such as "red_light", "changed_lane", "left_lane" follow_path Drives along a path of yours: steers and works the pedals to pass through the points, and ends at the last one, at a crash or after seconds . For planners and models that think in waypoints. Argument Type Unless given Meaning points list of list of number needed [[ahead, left], ...] in metres from where the car is now, nearest first speed number 8.0 m/s stop boolean false brake so as to stand at the last point seconds number 30.0 what_if Tries several ways to go on from now and tells how each ends; the world itself stays where it is. Changes nothing. Argument Type Unless given Meaning options object needed name -> [throttle, steering] to hold, a list of such pairs for each step of 0.05 s, or null for the built-in driver, such as {"brake": [-1, 0], "swerve left": [0, 0.3], "as usual": null} seconds number 4.0 remember Keeps this moment under a name, to come back to it with go_back. A new start forgets all. Argument Type Unless given Meaning name string needed go_back Returns to a remembered moment, as if nothing had happened since, and describes it. Argument Type Unless given Meaning name string needed What is there and what happened Group see . describe The situation as numbers: the own car, the traffic light, and the nearest vehicles and people with their ids. Changes nothing. Argument Type Unless given Meaning nearest integer 12 how many others to list look A picture of now: what a camera of the car sees, or the car and its surroundings from outside. Changes nothing. Argument Type Unless given Meaning camera string "0" its number or name kind string "rgb" map is a plan from above; one of rgb , depth , semantic , instance , edges , map view string "camera" camera: from the car; behind and above: from outside; one of camera , behind , above find_actors Vehicles and people with everything known about them: place, size, speed, lane, lamps. Nearest first. Changes nothing. Argument Type Unless given Meaning kind string "any" what to look for; one of any , vehicle , two_wheeler , person , child within number 80.0 metres where string only those ahead, behind, to the left or right of the car, or in its lane moving boolean only moving (true) or standing (false) who string one id or name instead most integer 30 road The road around the car: its lane, the lanes beside it and whether one may change, the next junction with the turns it allows and where they lead, the rule there, the next traffic light and its colour, crossings and signs ahead. Changes nothing. events What has happened since the start: crashes with whom, how fast and on which side, red lights run, lanes changed or left, leaving the road, arriving, and crashes of others. Changes nothing. Argument Type Unless given Meaning since number 0.0 seconds since the start kind string only events of this name Tell the car where and how to drive Group ego . go_to Gives the car a destination: a place, a lane, or a turn at the next junction. The built-in driver finds the way and follows it in drive ; the event "arrived" says when it is there. It then drives on. A place or lane beside the car makes it change lanes. Argument Type Unless given Meaning ahead number metres ahead of the car; with left left number lane integer the number of a lane from road x number map coordinates, as in describe ; with y y number turn string left, right or straight at the next junction within number 6.0 metres at which it counts as arrived set_driver Tells the built-in driver how to drive the car from now on. What is left out stays as it is. style="normal" undoes everything. Argument Type Unless given Meaning style string sets all of the following at once; one of cautious , normal , aggressive max_speed number m/s; 0 stops the car speed_share number share of the speed limit it drives at, 0.05 to 3 gap_seconds number kept to the car ahead gap_metres number kept to the car ahead when standing change_lanes boolean whether it overtakes on its own ignore_lights boolean ignore_signs boolean ignore_vehicles boolean ignore_people boolean Change the world around the car Group change . set_weather Changes the weather at once. Argument Type Unless given Meaning sky string "clear" one of clear , morning , cloudy , sunset , mist , night wet number 0.0 0 to 1 rain number 0.0 0 to 1 fog number 0.0 density per metre; 0.02 is thick night number 0.0 0 to 1 place Puts a vehicle or a person somewhere relative to the car. Vehicles take the nearest lane and then drive like the rest of the traffic; people stand until commanded. Argument Type Unless given Meaning kind string needed a vehicle from options , "person" or "child" ahead number needed left number 0.0 speed number 0.0 name string to speak of it later command Tells a vehicle or person what to do. It takes effect when time passes. Argument Type Unless given Meaning who string needed an id, a name, or "ego" for the own car under the built-in driver action string needed vehicles: brake (value: m/s²), go, speed (value: at most m/s), lane_left, lane_right, drive_to (ahead, left), ignore_red, fall (two-wheelers), remove. People: walk (value: m/s; ahead, left: where to), stop, fall, remove value number see the action ahead number with left : where to, metres from the own car left number set_light Sets a traffic light, and with it all that belong to the same direction; the crossing roads turn red for a green one. It stays so until set to auto. Everybody obeys it. Argument Type Unless given Meaning color string needed auto: by the clock again; one of green , yellow , red , auto light integer its id from road ; the next one ahead unless given stage Sets up a dangerous situation around the car now, in the running world, such as child_runs_out or cut_in. It happens as time passes. Argument Type Unless given Meaning scenario string needed a name from options seed integer 0 slippery Makes a round patch of the road slippery. It cannot be seen in pictures. Argument Type Unless given Meaning ahead number needed middle of the patch left number 0.0 radius number 5.0 grip number 0.15 1 dry asphalt, 0.7 wet, 0.3 snow, 0.1 ice wear_road_paint How much of the paint on the road is gone. Argument Type Unless given Meaning worn number needed 0 new, 1 nothing left Tasks with a goal and a score Group task . start_task Starts a world with a task: what to achieve, in how many seconds. Then act with any tool that lets time pass. Every drive and follow_path tells how the task stands, and it ends by itself with a score of 0 to 100. Argument Type Unless given Meaning task string needed a name from options seed integer 0 map string another map than the task's own weather string "clear" cameras string "front" front, surround, or none for numbers only; one of front , surround , none task_status How the task stands: the goal, seconds left, metres driven, what went wrong, and the result and score once it is over. Changes nothing. Datasets, maps, labels and failures, written into one folder Group data . make_dataset Drives by itself and writes a labelled dataset on this computer. Ends the running world. Argument Type Unless given Meaning name string needed a folder for it frames integer 50 1 to 2000 formats list of string ["coco"] map string "city" weather string "random" scenario string seed integer 0 case string only frames that are hard in this way, see options , hard_cases; it then chooses the weather and scenario find_frames Searches a dataset made with make_dataset. Changes nothing. Argument Type Unless given Meaning name string needed classes list of string such as ["person"] nearer number metres weather string event string scenario string most integer 20 check_labels Compares labels that somebody else made for the pictures of a dataset with the truth. Gives recall, precision and overlap for each class, and the worst mistakes. Changes nothing. Argument Type Unless given Meaning name string needed labels string needed a folder or file beside the dataset, as COCO, YOLO, Pascal VOC or OpenLABEL least_overlap number 0.5 export_map Writes the HD map of the running world on this computer. Returns the file. Argument Type Unless given Meaning name string needed format string "lanelet2" one of lanelet2 , opendrive , geojson , json find_failures Searches for situations in which the built-in driver crashes, and for the last moment at which it could still have been avoided. Ends the running world. For a driver of your own use streetloom search --policy or streetloom.search.search . Argument Type Unless given Meaning scenarios list of string ["surprises"] "surprises", "accidents", "all", or names tries integer 200 1 to 5000 seconds number 12.0 seed integer 0 weather string "clear" map string save_as string a folder for the report

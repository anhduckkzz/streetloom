# MCP for AI assistants

> Gives Claude and other assistants a world to act in: they start it, drive it, look at it and collect data, in plain language.

The [Model Context Protocol](https://modelcontextprotocol.io) is the common way to give tools to AI assistants. `streetloom mcp` is a server for it. An assistant that is connected can answer questions such as "What does the camera see when a child runs out from behind a van at night?" by trying it.

## Connect

```bash
pip install ".[mcp]"    # in the folder you cloned
streetloom download city
```

::: tabs
== Claude Code

```bash
claude mcp add streetloom -- streetloom mcp
```

== Claude Desktop

Settings, Developer, Edit Config, then add:

```json title="claude_desktop_config.json"
{
  "mcpServers": {
    "streetloom": { "command": "streetloom", "args": ["mcp"] }
  }
}
```

== Cursor

```json title=".cursor/mcp.json"
{
  "mcpServers": {
    "streetloom": { "command": "streetloom", "args": ["mcp"] }
  }
}
```

== VS Code

```json title=".vscode/mcp.json"
{
  "servers": {
    "streetloom": { "type": "stdio", "command": "streetloom", "args": ["mcp"] }
  }
}
```

== HTTP

```bash
streetloom mcp --http --port 7078
```

The address is then `http://127.0.0.1:7078/mcp`. It can only be reached from the same machine.
:::

::: tip
If the program cannot find `streetloom`, give the full path of the command. `where streetloom` on Windows and `which streetloom` elsewhere print it. With a virtual environment, that is the one in its `Scripts` or `bin` folder.
:::

## Things to ask for

- "Start the region map at sunset and drive for ten seconds. Describe what you pass."
- "Put a broken-down truck 50 metres ahead in our lane. Does the built-in driver get round it?"
- "Compare how far the camera sees a pedestrian in clear weather and in thick fog."
- "Drive until something surprising happens, then compare braking, swerving left and swerving right from that moment."
- "Make a dataset of 300 frames with children running into the road, in YOLO format, and show me five of the nearest."
- "Drive yourself: look, decide on throttle and steering, and try to reach the next junction."

## How a session goes

Time stands still between calls, so the assistant can think as long as it likes. `look` returns a picture, `describe` the same situation as numbers, and `drive` lets time pass. `what_if` compares several ways to go on without taking any of them, `remember` and `go_back` return to an earlier moment. The same seed and the same calls give the same result.

```text
start(map="region", weather="rain", seed=4)
place(kind="bus", ahead=40, name="bus")
drive(seconds=3)
look(kind="rgb")
command(who="bus", action="lane_left")
drive(seconds=2, throttle=0.2, steering=0.0)
describe(nearest=5)
```

![What look returned after such a session.](mcp_bus.webp)

## Tools

options options () The names to choose from: maps, weather, scenarios, sensor rigs, vehicles, dataset formats. start start ( map : str = 'city' , weather : str = 'clear' , scenario : str = '' , seed : int = 0 , cameras : str = 'front' , rig : str = '' , vehicles : int = 60 , pedestrians : int = 60 , width : int = 960 , height : int = 540 ) Starts a new world and ends the one before. scenario : a surprise or accident to set up, "" for ordinary traffic. cameras : front or surround (6 cameras); rig : the sensors of a known dataset instead. drive drive ( seconds : float = 1.0 , throttle : float | None = None , steering : float | None = None ) Lets time pass, and stops early at a crash. With throttle (-1 full brake to 1) or steering (-1 right to 1 left) you drive and they are held; without both the built-in driver does. Returns what happened and the new situation. what_if what_if ( options : dict [ str , list [ float ] | None ], seconds : float = 4.0 ) Tries several ways to go on from now and tells how each ends; the world itself stays where it is. options : name -> [throttle, steering] to hold, or null for the built-in driver, such as {"brake": [-1, 0], "swerve left": [0, 0.3], "as usual": null}. remember remember ( name : str ) Keeps this moment under a name, to come back to it with go_back. A new start forgets all. go_back go_back ( name : str ) Returns to a remembered moment, as if nothing had happened since, and describes it. look look ( camera : str = '0' , kind : str = 'rgb' ) What a camera sees now. camera : its number or name. kind : rgb, depth, semantic, instance, edges, or map for a plan from above. describe describe ( nearest : int = 12 ) The situation as numbers: the own car, the traffic light, and the nearest vehicles and people with their ids. set_weather set_weather ( sky : str = 'clear' , wet : float = 0.0 , rain : float = 0.0 , fog : float = 0.0 , night : float = 0.0 ) Changes the weather at once. sky : clear, morning, cloudy, sunset, mist, night. wet, rain, night: 0 to 1; fog: density per metre, 0.02 is thick. place place ( kind : str , ahead : float , left : float = 0.0 , speed : float = 0.0 , name : str = '' ) Puts a vehicle (see options), a "person" or a "child" somewhere relative to the car. Vehicles take the nearest lane and then drive like the rest of the traffic; people stand until commanded. name : to speak of it later. command command ( who : str , action : str , value : float | None = None , ahead : float | None = None , left : float | None = None ) Tells a vehicle or person (id or name) what to do. Vehicles: brake (value: m/s²), go, speed (value: at most m/s), lane_left, lane_right, drive_to (ahead, left), ignore_red, fall (cyclists, motorbikes, scooters). People: walk (value: m/s, ahead and left: where to), stop, fall. make_dataset make_dataset ( name : str , frames : int = 50 , formats : list [ str ] = [ 'coco' ], map : str = 'city' , weather : str = 'random' , scenario : str = '' , seed : int = 0 , case : str = '' ) Drives by itself and writes a labelled dataset on this computer. Ends the running world. At most 2000 frames. case : only frames that are hard in this way, such as hidden_person, worn_lines, night, far_light, crowd (see options , hard_cases); it then chooses the weather and scenario. find_frames find_frames ( name : str , classes : list [ str ] | None = None , nearer : float | None = None , weather : str | None = None , event : str | None = None , scenario : str | None = None , most : int = 20 ) Searches a dataset made with make_dataset, for example classes=["person"], nearer=15. check_labels check_labels ( name : str , labels : str , least_overlap : float = 0.5 ) Compares labels that somebody else made for the pictures of a dataset with the truth. labels : name of a folder or file beside the dataset, as COCO, YOLO, Pascal VOC or OpenLABEL. Gives recall, precision and overlap for each class, and the worst mistakes. export_map export_map ( name : str , format : str = 'lanelet2' ) Writes the HD map of the running world on this computer: lanelet2, opendrive, geojson or json. Returns the file. wear_road_paint wear_road_paint ( worn : float ) How much of the paint on the road is gone: 0 new, 1 nothing left. stop stop () Ends the running world and frees the GPU.

## What it may do

The server works with your rights on your computer. Its tools can start a simulator, and write datasets into one folder: `streetloom_data` where the server was started, or `STREETLOOM_DATA`. They cannot write elsewhere, run commands or read other files. `map` accepts names and paths of map files.

[Plugins](plugins) that are installed appear in `options` and can be used by the assistant too.

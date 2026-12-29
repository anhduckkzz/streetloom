title: MCP for AI assistants
description: Gives Claude and other assistants a world to act in: they start it, drive it, look at it and collect data, in plain language.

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

::: auto tools

## What it may do

The server works with your rights on your computer. Its tools can start a simulator, and write datasets into one folder: `streetloom_data` where the server was started, or `STREETLOOM_DATA`. They cannot write elsewhere, run commands or read other files. `map` accepts names and paths of map files.

[Plugins](plugins) that are installed appear in `options` and can be used by the assistant too.

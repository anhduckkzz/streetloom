"""The simulator for AI assistants, over the Model Context Protocol. Needs: pip install mcp

    claude mcp add streetloom -- streetloom mcp                                 # Claude Code
    {"mcpServers": {"streetloom": {"command": "streetloom", "args": ["mcp"]}}}  # most other programs

It offers the tools of `streetloom.tools`, the guides of `streetloom.skills` as resources, and prompts to begin with. To let an assistant work in a simulator that your own program has made:

    streetloom.mcp_server.build(streetloom.tools.Session(env)).run(transport="streamable-http")
"""
import inspect, json
from .tools import INSTRUCTIONS, TOOLS, Any, Picture, Session, chosen, to_json

PROMPTS = dict(
    explore=("Look around and describe what happens", "Use the streetloom tools. Call `options`, start a world on the map {map}, drive for a while and look through the camera now and then. Tell me in plain words what the surroundings, the traffic and the weather are like, and what stood out."),
    test_driver=("Find out where the built-in driver fails", "Use the streetloom tools. Call `find_failures` with about 300 tries. Take the worst failure, set up the same kind of situation with `start` and `stage`, remember a moment before it, and compare ways out with `what_if`. Report what fails, how often, and what would have helped."),
    drive_yourself=("Drive a task yourself", "Use the streetloom tools. Call `start_task` with the task {task}. Then drive it yourself: read `road`, `describe` and `look`, decide, act with `follow_path` or `drive`, and check `task_status` until it is over. Act in short steps near others. Report the score and what you would do better."))

def build(session=None, groups=None):
    """The MCP server, for `run()` or to mount in a program of yours. `groups`: only the tools of these groups, see `streetloom.tools.GROUPS`."""
    try: from mcp.server.mcpserver import Image, MCPServer as Base; from mcp.server.mcpserver.exceptions import ToolError          # version 2 of the SDK
    except ImportError:
        try: from mcp.server.fastmcp import FastMCP as Base, Image; from mcp.server.fastmcp.exceptions import ToolError
        except ImportError: raise ImportError('MCP needs Python 3.10 or newer and: pip install mcp') from None
    from mcp.types import ToolAnnotations
    from pydantic import Field
    from typing import Annotated
    from . import skills
    class Server(Base):
        async def call_tool(self, name, arguments, *a, **k):
            if name in TOOLS:      # an argument that does not exist is a mistake to tell, not to pass over
                try: TOOLS[name].check(arguments)
                except ValueError as e: raise ToolError(str(e)) from None
            return await super().call_tool(name, arguments, *a, **k)
    s = session or Session(); m = Server("streetloom", instructions=INSTRUCTIONS)
    def content(v):
        """Pictures as pictures, all else as JSON."""
        found = []
        def take(v):
            if isinstance(v, Picture): found.append(Image(data=v.jpeg(), format="jpeg")); return f"picture {len(found)}, below"
            return {k: take(x) for k, x in v.items()} if isinstance(v, dict) else [take(x) for x in v] if isinstance(v, (list, tuple)) else v
        r = take(v); return found[0] if isinstance(v, Picture) else [json.dumps(to_json(r), indent=1), *found]
    def offer(t):
        mixed = t.returns in (Any, Picture)
        def run(**k):
            """Mistakes reach the assistant with their message, so that it can put them right; version 2 of the SDK hides those of other errors."""
            try: r = s.call(t.name, k); return content(r) if mixed else to_json(r)
            except (ValueError, TypeError, RuntimeError, OSError, ImportError) as e: raise ToolError(str(e)) from e
        def note(q):
            row = t.schema["properties"][q.name]; more = {"json_schema_extra": {"enum": row["enum"]}} if "enum" in row else {}; return Annotated[t.hints[q.name], Field(description=row.get("description"), **more)]
        run.__name__ = t.name; run.__doc__ = t.about; p = [q.replace(annotation=note(q), default=list(q.default) if isinstance(q.default, tuple) else q.default, kind=q.KEYWORD_ONLY) for q in t.parameters]; back = {} if mixed else {"return": t.returns}
        run.__signature__ = inspect.Signature(p, return_annotation=back.get("return", inspect.Signature.empty)); run.__annotations__ = {**{q.name: q.annotation for q in p}, **back}
        m.tool(annotations=ToolAnnotations(readOnlyHint=t.reads, destructiveHint=False, openWorldHint=False))(run)
    for t in chosen(groups): offer(t)
    @m.resource("streetloom://guide", name="guide", description="How to work with the simulator through its tools", mime_type="text/markdown")
    def guide() -> str: return skills.read("streetloom-operate")
    @m.resource("streetloom://skills/{name}", name="skill", description=f"A guide for one kind of work: {', '.join(skills.names())}", mime_type="text/markdown")
    def skill(name: str) -> str: return skills.read(name)
    @m.resource("streetloom://options", name="options", description="Names of maps, weather, scenarios, tasks, rigs and vehicles", mime_type="application/json")
    def options() -> str: return json.dumps(s.call("options"))
    @m.resource("streetloom://situation", name="situation", description="The running world as numbers", mime_type="application/json")
    def situation() -> str: return json.dumps(to_json(dict(status=s.call("status"), **({"situation": s.call("describe")} if s.env else {}))))
    @m.prompt(name="explore", description=PROMPTS["explore"][0])
    def explore(map: str = "region") -> str: return PROMPTS["explore"][1].format(map=map)
    @m.prompt(name="test_driver", description=PROMPTS["test_driver"][0])
    def test_driver() -> str: return PROMPTS["test_driver"][1]
    @m.prompt(name="drive_yourself", description=PROMPTS["drive_yourself"][0])
    def drive_yourself(task: str = "reach_destination") -> str: return PROMPTS["drive_yourself"][1].format(task=task)
    return m
def main(http=False, port=7078, groups=None):
    m = build(groups=groups)
    if not http: m.run(); return
    if hasattr(m, "settings") and hasattr(m.settings, "port"): m.settings.port = port; m.run(transport="streamable-http")      # version 1 of the SDK
    else: m.run(transport="streamable-http", port=port)

# Streetloom for agents

Streetloom is a driving simulator that programs operate. This file is for AI coding agents: how to use it, and how to change it.

## Use it

- Connected over MCP (`.mcp.json` here starts `streetloom mcp`)? Call `options`, then `start`. The resource `streetloom://guide` says how to work.
- From a shell: `streetloom tools` lists every function, `streetloom tools NAME` explains one, `streetloom api` serves them over HTTP, `streetloom call NAME key=value` calls one.
- From Python: `streetloom.make(...)` for batches of worlds as tensors, `streetloom.tools.Session()` for the same functions as MCP.
- Guides for single jobs are in `python/streetloom/skill_files/*/SKILL.md`. `streetloom skills install .claude/skills` copies them to another project.
- `streetloom doctor` says what is missing. The city data (1.55 GB) comes with `streetloom download city`; ask before you download it.

Do not guess names of maps, scenarios, vehicles or settings: `streetloom names` prints them.

## Change it

| Where | What |
|---|---|
| `src/sim.rs`, `src/sim/` | traffic, people, physics. One world is decided by its seed and its calls alone |
| `src/engine.rs`, `src/street.rs`, `shaders/` | the renderer |
| `src/capi.rs` | what Python can reach; signatures again in `_library()` of `python/streetloom/__init__.py` |
| `python/streetloom/tools.py` | the functions for agents. MCP, HTTP, command line, schemas and documentation are made from this one list |
| `python/streetloom/tasks.py` | goals and scores |
| `docs/pages/` | the documentation; `python docs/build.py` builds it and fails on broken links |

```sh
cargo build --release --locked && cargo test --release     # the engine
sh build_shaders.sh                                        # only after changes in shaders/; needs glslc
pytest -q tests/test_agents.py                             # one file at a time; most need a GPU
```

Python looks for the library in `bin/` before `target/release/`: copy it there after a build if that folder exists.

Rules that tests hold you to: the same seed and calls give the same numbers and pictures; time passes only in a step; a tool's docstring and type hints are its interface, so write them for a reader who sees nothing else; errors say what to do instead; code blocks in the documentation run. Version news belongs in `docs/pages/changelog.md` only.

title: HTTP API
description: The tools over plain HTTP, with an OpenAPI description: JSON in, JSON out, from any language.

```bash
streetloom api                      # http://127.0.0.1:7079
```

Each [tool](agents#all-tools) is an address. The body holds its arguments, the answer its result.

```bash
curl -X POST localhost:7079/v1/tools/start -H "Content-Type: application/json" -d '{"map": "region", "seed": 4}'
curl -X POST localhost:7079/v1/tools/drive -H "Content-Type: application/json" -d '{"seconds": 2, "speed": 8}'
curl -X POST localhost:7079/v1/tools/look  -H "Content-Type: application/json" -H "Accept: image/jpeg" -d '{}' -o now.jpg
```

| Address | |
|---|---|
| `POST /v1/tools/{name}` | calls a tool: `{"ok": true, "result": ...}`, or status 400 with `{"ok": false, "error": "what to change"}` |
| `GET /v1/tools?style=openai` | all tools with their schemas, for `anthropic`, `openai`, `openai-responses` or `mcp` |
| `GET /openapi.json` | the description as OpenAPI 3.1, for generated clients and API tools |
| `GET /v1/sessions`, `DELETE /v1/sessions/{name}` | the sessions that are open, and the end of one |

Pictures come as base64 in JSON, or as the file itself when the request accepts `image/jpeg`.

## Sessions

All callers share one world, so a script and an assistant can work on the same scene. Whoever wants a world of their own sends a name in the header `Streetloom-Session`. `--most` limits how many there are, 4 unless given. Calls to one session wait for each other.

## From Python and the shell

```python
import streetloom

with streetloom.http_api.Server(port=0) as server:          # beside your program, on a free port
    client = streetloom.http_api.Client(server.url)
    client.start(map="region", cameras="none", vehicles=10)
    print(client.drive(seconds=2)["car"]["speed"])
```

```bash
streetloom call start map=region seed=4
streetloom call drive seconds=2 speed=8
streetloom call look view=behind --out behind.jpg
```

## Security

The server listens on this machine only. To open it to others give `--host` and a token, which callers send as `Authorization: Bearer TOKEN`; without a token it refuses to start. There is no encryption: use an SSH tunnel or a proxy with TLS across networks you do not trust. Requests from web pages of other sites are turned away. Whoever can call the tools can start simulators and write datasets into the folder `streetloom_data`, or `STREETLOOM_DATA`. `--groups see time ego` offers only some groups of tools.

For tensors and batches of worlds over a network use [Remote](remote), which sends raw arrays.

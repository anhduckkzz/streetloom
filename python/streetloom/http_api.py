"""The tools over plain HTTP, for programs in any language: JSON in, JSON out, described by OpenAPI.

    streetloom api                                                                 # http://127.0.0.1:7079
    curl -X POST localhost:7079/v1/tools/start -H "Content-Type: application/json" -d '{"map": "region", "seed": 4}'
    curl -X POST localhost:7079/v1/tools/look  -H "Content-Type: application/json" -H "Accept: image/jpeg" -d '{}' -o now.jpg

    with streetloom.http_api.Server(session=streetloom.tools.Session(env), port=0) as s: print(s.url)      # over a simulator of your own program

Each name in the header `Streetloom-Session` has a world of its own; without the header all share one. Nobody but this machine can connect unless `host` says so; then set a token."""
import hmac, json, os, re, socket, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from .tools import GROUPS, INSTRUCTIONS, TOOLS, Picture, Session, chosen, schemas, to_json

PORT = 7079; BODY = 8 << 20; LOCAL = ("127.0.0.1", "localhost", "::1")
MISTAKES = (ValueError, TypeError, RuntimeError, OSError, ImportError)

def openapi(url=f"http://127.0.0.1:{PORT}", groups=None):
    """The description of the API, as OpenAPI 3.1."""
    from . import __version__
    ref = lambda n: {"$ref": f"#/components/schemas/{n}"}; body = lambda s: {"application/json": {"schema": s}}; who = [{"name": "Streetloom-Session", "in": "header", "required": False, "schema": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,64}$"}, "description": "A name for a world of your own; without it all callers share one."}]
    bad = {"400": dict(description="The call was wrong; `error` says what to change", content=body(ref("Error"))), "401": dict(description="The token is missing or wrong", content=body(ref("Error"))), "415": dict(description="Arguments without `Content-Type: application/json`", content=body(ref("Error")))}; paths = {}
    for t in chosen(groups):
        good = body({"type": "object", "properties": {"ok": {"const": True}, "result": ref("Picture") if t.returns is Picture else {"type": "string"} if t.returns is str else {"type": "object"} if t.returns is dict else {}}, "required": ["ok", "result"]})
        if t.returns is Picture: good["image/jpeg"] = {"schema": {"type": "string", "format": "binary"}}
        paths[f"/v1/tools/{t.name}"] = {"post": dict(operationId=t.name, tags=[t.group], summary=t.about.split(". ")[0].rstrip("."), description=t.about, parameters=who, requestBody=dict(required="required" in t.schema, content=body(t.schema)), responses={"200": dict(description="Done", content=good), **bad})}
    paths["/v1/tools"] = {"get": dict(operationId="listTools", tags=["about"], summary="All tools with their schemas", parameters=[{"name": "style", "in": "query", "schema": {"type": "string", "enum": ["anthropic", "openai", "openai-responses", "mcp"], "default": "mcp"}}], responses={"200": dict(description="A list", content=body({"type": "array", "items": {"type": "object"}}))})}
    paths["/v1/sessions"] = {"get": dict(operationId="listSessions", tags=["about"], summary="Names of the sessions that are open", responses={"200": dict(description="Names", content=body({"type": "array", "items": {"type": "string"}}))})}
    paths["/v1/sessions/{name}"] = {"delete": dict(operationId="closeSession", tags=["about"], summary="Ends a session and frees its memory", parameters=[{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}], responses={"200": dict(description="Done", content=body({"type": "object"})), "404": dict(description="No such session", content=body(ref("Error")))})}
    return {"openapi": "3.1.0", "info": dict(title="Streetloom", version=__version__, description=INSTRUCTIONS, license=dict(name="MIT", identifier="MIT")), "servers": [dict(url=url)], "tags": [dict(name=k, description=v) for k, v in GROUPS.items()] + [dict(name="about", description="About this server")], "security": [{}, {"token": []}], "paths": paths,
            "components": {"securitySchemes": {"token": {"type": "http", "scheme": "bearer"}}, "schemas": {"Error": {"type": "object", "properties": {"ok": {"const": False}, "error": {"type": "string"}}, "required": ["ok", "error"]},
                "Picture": {"type": "object", "properties": {"type": {"const": "image"}, "media_type": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"}, "data": {"type": "string", "contentEncoding": "base64"}}, "required": ["type", "media_type", "data"]}}}}

class Server:
    """`session`: the one that callers without a name share. `most`: how many sessions may be open. `groups`: only these tools. Use `run()`, or `with Server() as s` to have it beside your program."""
    def __init__(self, session=None, host="127.0.0.1", port=PORT, token=None, most=4, groups=None):
        self.token = token or os.environ.get("STREETLOOM_TOKEN") or None; self.most = most; self.sessions = {"": session} if session else {}; self._given = session; self.lock = threading.Lock(); self.tools = {t.name for t in chosen(groups)}; self.groups = groups; self.local = host in LOCAL
        if not self.local and not self.token: raise ValueError("whoever can reach this address could use the simulator and write files: set a token, or keep to 127.0.0.1")
        server = self
        class Handler(_Handler): owner = server
        self.http = ThreadingHTTPServer((host, port), Handler); self.http.daemon_threads = True; self.host, self.port = self.http.server_address[:2]; self.url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{self.port}"
    def session(self, name):
        with self.lock:
            if name not in self.sessions:
                if len(self.sessions) >= self.most: raise ValueError(f"{self.most} sessions are open already: end one with DELETE /v1/sessions/NAME")
                self.sessions[name] = Session()
            return self.sessions[name]
    def end(self, name):
        with self.lock: s = self.sessions.pop(name, None)
        if s: s.close()
        return s is not None
    def run(self): self.http.serve_forever(poll_interval=.2)
    def start(self): threading.Thread(target=self.run, daemon=True).start(); return self
    def close(self):
        self.http.shutdown(); self.http.server_close()
        for n in list(self.sessions):
            if self.sessions[n] is not self._given: self.end(n)
    def __enter__(self): return self.start()
    def __exit__(self, *a): self.close()

class _Handler(BaseHTTPRequestHandler):
    owner = None; protocol_version = "HTTP/1.1"; server_version = "streetloom"; sys_version = ""; timeout = 120
    def log_message(self, *a): pass
    def _send(self, code, body, kind="application/json", **more):
        b = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode(); self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b))); self.send_header("X-Content-Type-Options", "nosniff"); [self.send_header(k.replace("_", "-"), v) for k, v in more.items()]; self.end_headers(); self.wfile.write(b)
    def _no(self, code, text, **more):
        """Refuses and hangs up, but only once the caller has sent everything: to close on data that nobody read cuts the connection, and the reason is lost."""
        self.close_connection = True; self._send(code, dict(ok=False, error=text), Connection="close", **more)
        try:
            self.connection.shutdown(socket.SHUT_WR); self.connection.settimeout(2); left = 8 * BODY
            while left > 0 and (b := self.rfile.read1(1 << 16)): left -= len(b)
        except OSError: pass
    def _may(self):
        """Web pages in a browser of this machine must not get in: they come with a foreign Origin, or with a foreign name for this address."""
        host = re.sub(r":\d+$", "", self.headers.get("Host", "")).strip("[]"); origin = self.headers.get("Origin")
        if self.owner.local and host not in LOCAL or origin and urlsplit(origin).hostname not in LOCAL: self._no(403, "this address is not for web pages"); return False
        if self.owner.token and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {self.owner.token}".encode()): self._no(401, "the token is missing or wrong: send the header Authorization: Bearer TOKEN", WWW_Authenticate="Bearer"); return False
        return True
    def do_GET(self):
        if not self._may(): return
        u = urlsplit(self.path); o = self.owner
        try:
            if u.path == "/": from . import __version__; self._send(200, dict(name="streetloom", version=__version__, about=INSTRUCTIONS, tools="/v1/tools", call="POST /v1/tools/{name}", openapi="/openapi.json"))
            elif u.path == "/openapi.json": self._send(200, openapi(o.url, o.groups))
            elif u.path == "/v1/tools": self._send(200, schemas(parse_qs(u.query).get("style", ["mcp"])[0], o.groups))
            elif u.path == "/v1/sessions":
                with o.lock: n = list(o.sessions)
                self._send(200, n)
            else: self._no(404, f"there is nothing at {u.path[:100]}; see /openapi.json")
        except ValueError as e: self._no(400, str(e))
    def do_DELETE(self):
        if not self._may(): return
        m = re.fullmatch(r"/v1/sessions/([\w.-]{1,64})", self.path); self._send(200, dict(ok=True)) if m and self.owner.end(m[1]) else self._no(404, "there is no such session")
    def do_PUT(self):
        if self._may(): self._no(405, "calls are made with POST, questions with GET", Allow="GET, POST, DELETE")
    do_PATCH = do_TRACE = do_OPTIONS = do_PUT
    def do_POST(self):
        if not self._may(): return
        m = re.fullmatch(r"/v1/tools/(\w{1,64})", urlsplit(self.path).path); o = self.owner; size = self.headers.get("Content-Length", "0"); who = self.headers.get("Streetloom-Session", "")
        if not m: return self._no(404, "calls go to /v1/tools/NAME")
        if m[1] not in o.tools: return self._no(404, f"there is no tool {m[1]!r}; there are {', '.join(sorted(o.tools))}")
        if not size.isdigit() or self.headers.get("Transfer-Encoding"): return self._no(411, "send the arguments with a Content-Length")
        if int(size) > BODY: return self._no(413, "the arguments are too large")
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json": return self._no(415, "send the arguments as JSON with Content-Type: application/json")
        if who and not re.fullmatch(r"[\w.-]{1,64}", who): return self._no(400, "a session has a name of letters, digits, dot, dash and underscore")
        raw = self.rfile.read(int(size))
        try: k = json.loads(raw or b"{}")
        except ValueError as e: return self._no(400, f"the arguments are not JSON: {e}")
        try:
            if m[1] == "batch" and isinstance(k, dict):
                for c in k.get("calls") or ():
                    if isinstance(c, dict) and (c.get("tool") or c.get("name")) in set(TOOLS) - o.tools: raise ValueError(f"the tool {c.get('tool') or c.get('name')} is not offered here")
            r = o.session(who).call(m[1], k)
        except MISTAKES as e: return self._send(400, dict(ok=False, error=str(e)))
        except Exception as e: return self._send(500, dict(ok=False, error=f"{type(e).__name__}: {e}"))
        if isinstance(r, Picture) and "image/jpeg" in self.headers.get("Accept", ""): return self._send(200, r.jpeg(), "image/jpeg")
        self._send(200, dict(ok=True, result=to_json(r)))

class Client:
    """Calls the tools of a server: `Client().call("drive", {"seconds": 2})` or `Client().drive(seconds=2)`. A picture comes as a dict with base64 in `data`."""
    def __init__(self, url=f"http://127.0.0.1:{PORT}", token=None, session="", timeout=600.): self.url, self.token, self.name, self.timeout = url.rstrip("/"), token or os.environ.get("STREETLOOM_TOKEN"), session, timeout
    def call(self, name, arguments=None):
        import urllib.error, urllib.request
        h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.token}"} if self.token else {}), **({"Streetloom-Session": self.name} if self.name else {})}; q = urllib.request.Request(f"{self.url}/v1/tools/{name}", json.dumps(to_json(arguments or {})).encode(), h)
        try:
            with urllib.request.urlopen(q, timeout=self.timeout) as r: return json.load(r)["result"]
        except urllib.error.HTTPError as e:
            try: text = json.load(e)["error"]
            except (ValueError, KeyError): text = str(e)
            raise ValueError(text) from None
        except urllib.error.URLError as e: raise ConnectionError(f"no answer from {self.url}: {e.reason}; start it with: streetloom api") from None
    def __getattr__(self, name):
        if name.startswith("_"): raise AttributeError(name)
        return lambda **k: self.call(name, k)

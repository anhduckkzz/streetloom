# Network protocol

> How streetloom serve talks, for clients in other languages.

A client opens a TCP connection, port 7077 unless told otherwise, sends one request at a time and waits for its answer.

A message, in both directions: length of the header (4 bytes, big endian), the header (JSON, UTF-8), then the arrays one after the other (little endian, C order).
The header has "arrays": [[name, type, shape], ...] with types as in numpy ("|u1", "<f4", "<i4", "<i8", ...). Requests have "op"; answers have "ok", and "error" if it is false.
  hello      token, version                 -> version, names
  make       settings, map (array, optional: a file), map_type  -> worlds, cameras, lidars, radars, width, height, dt, cars, people, max_steps, voxels
  reset      seed, worlds, only             -> the observations
  step       actions (array, optional), images, only  -> the observations, _reward, _terminated, _truncated, _flags, _steps, _ego
  weather    values, world      order  world, what, actor, numbers -> actor      actors  world -> rows, about      lanes  world, radius -> lines      stats -> stats
  fly        place, at, yaw, pitch (no place: back on the car)     own_car  on     look  only -> the observations     paint  worn, world -> worn     map -> map (array: JSON)
  save       world, forget (numbers no longer needed)  -> moment (a number)     restore  moment, worlds, images, only  -> the observations
  what_if    names, seconds, world, images, option arrays 0, 1 ... (throttle and steering for each step; none for the built-in driver)  -> outcomes, arrays path.0, pictures.0 ...

## An exchange

```text
client  {"op": "hello", "version": 1, "token": "my-secret", "arrays": []}
server  {"ok": true, "version": 1, "names": {"map": ["city", ...], ...}, "arrays": []}
client  {"op": "make", "settings": {"map": "region", "cameras": "front"}, "arrays": []}
server  {"ok": true, "worlds": 1, "cameras": [...], "dt": 0.05, ..., "arrays": []}
client  {"op": "reset", "seed": 0, "worlds": null, "only": ["rgb", "ego"], "arrays": []}
server  {"ok": true, "arrays": [["rgb", "|u1", [1, 1, 720, 1280, 3]], ["ego", "<f4", [1, 15]]]}   and 2764860 bytes
client  {"op": "step", "arrays": [["actions", "<f4", [1, 2]]]}   and 8 bytes
```

Lists, as with cameras of different sizes, arrive as `rgb.0`, `rgb.1` and so on.

## A client

The core of one, in Python without Streetloom:

```python
import json, socket, struct

def send(sock, header, *arrays):
    head = json.dumps({**header, "arrays": [[n, a.dtype.str, a.shape] for n, a in arrays]}).encode()
    sock.sendall(struct.pack(">I", len(head)) + head + b"".join(a.tobytes() for _, a in arrays))

def receive(sock):
    import numpy as np
    def exactly(n):
        data = bytearray()
        while len(data) < n:
            part = sock.recv(min(n - len(data), 1 << 20))
            if not part: raise ConnectionError("closed")
            data += part
        return bytes(data)
    header = json.loads(exactly(struct.unpack(">I", exactly(4))[0])); out = {}
    for name, kind, shape in header["arrays"]:
        d = np.dtype(kind); out[name] = np.frombuffer(exactly(d.itemsize * int(np.prod(shape))), d).reshape(shape)
    if not header["ok"]: raise RuntimeError(header["error"])
    return header, out

import streetloom
with streetloom.remote.Server(port=0) as server, socket.create_connection(("localhost", server.port)) as s:
    send(s, dict(op="hello", version=1)); receive(s)
    send(s, dict(op="make", settings=dict(cameras=None))); receive(s)
    send(s, dict(op="reset", seed=0)); header, obs = receive(s)
    assert obs["ego"].shape == (1, 15)
```

## Limits

A header may have 16 MiB and the arrays of a request 64 MiB. Only integers and floating-point numbers are accepted. A wrong token or version ends the connection.

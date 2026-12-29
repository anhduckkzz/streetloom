title: Remote simulator
description: Run the simulator on the machine with the GPU and drive it from another one, or from another program.

## Start a server

```bash
streetloom serve                                              # for programs on this machine
streetloom serve --host 0.0.0.0 --token my-secret             # for others too
```

## Connect

```python notest
import streetloom

env = streetloom.connect("gpu-box:7077", token="my-secret", map="region", cameras="front")
obs = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([[0.3, 0.0]])
env.world(0).car(ahead=20, speed=4)                           # scenarios can be steered from here as well
env.close()
```

What `connect` returns behaves like an `Env`. The differences:

- Observations are always numpy arrays, and copies that you may keep.
- Scenarios, rewards, sensors and networks are given by name. A function of your own has to be known to the server as a [plugin](plugins).
- A map file of yours is sent along. Other paths are those of the server.

Each connection has a simulator of its own, which ends with it. `--most` limits how many there may be.

## Send only what you need

Pictures are large: six cameras with four outputs are about 70 MB for each step. `only` picks the observations that travel:

```python
import streetloom

with streetloom.remote.Server(port=0) as server:              # a server inside this program, on a free port
    env = streetloom.connect(f"localhost:{server.port}", cameras="front", width=320, height=180, only=("rgb", "ego"))
    obs = env.reset(seed=0)
    assert set(obs) == {"rgb", "ego"}
    obs, *_ = env.step(only=("ego",))
    env.close()
```

## Security

The token keeps others out, but the connection is not encrypted. Beyond a network you trust, put it into an SSH tunnel and let the server listen on its own machine only:

```bash
ssh -L 7077:localhost:7077 gpu-box
```

Without a token the server refuses to listen for other machines. Messages are JSON and plain numbers, never code or pickles, and their size is limited.

## Other languages

The [protocol](protocol) is short: a length, a JSON header and raw arrays. A client takes about fifty lines in most languages.

title: Configuration files
description: A whole run in one file: what to simulate, how long, and what to write. Easy to keep, compare and share.

```bash
streetloom init run.toml          # writes the example below
streetloom run run.toml
```

::: auto config

TOML, JSON and YAML all work, by the ending of the file.

## The parts

| Part | Contents |
|---|---|
| `plugins` | modules to load first, so that their [names](plugins) can be used |
| `[env]` | everything that [`make`](settings) takes, with the same names |
| `[run]` | `seed`, `steps`, and `policy` as `module:function` |
| `[dataset]` | `folder`, `formats`, `frames` for each world, `every`, `scene`, `val`, and the other settings of a [dataset](datasets). Leave this part out to only drive |

Unknown settings are refused, with the nearest name that exists:

```text
[env]: unknown setting 'wether'; did you mean 'weather'? Choose from ...
```

## Change single values

```bash
streetloom run run.toml --set env.weather=night --set env.worlds=8 --set 'env.scenario=["cut_in","pile_up"]'
```

What follows `=` is read as JSON if it can be, else as text.

## Your own driver

`policy` names a function that gets the observations and returns the actions:

```python title="my_package.py"
import numpy as np

def drive(obs):
    return np.stack([np.full(len(obs["ego"]), .2), -obs["ego"][:, 7]], 1)
```

```toml title="run.toml"
[run]
policy = "my_package:drive"
```

## From Python

```python
import streetloom

c = streetloom.config.load({"env": {"cameras": None, "device": "cpu"}, "run": {"steps": 50}}, {"env.worlds": 4})
summary = streetloom.config.run(c, say=None)
print(summary)                                    # steps, crashes, red lights, metres

env = c.make()                                    # or only the environment
env.close()
```

`load` takes the path of a file or a dict. `c.to_dict()` gives everything back, for your experiment tracker.

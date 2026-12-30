title: Recorded drives
description: Who was where at every step, for motion forecasting and planning. As Waymo Motion, Argoverse 2, OpenSCENARIO, OSI or OpenLABEL.

Without cameras many worlds run at once, and nothing touches the graphics card.

```bash
streetloom motion out --format waymo --worlds 32 --seconds 300 --scenario all
```

```python
import os, streetloom, tempfile
from streetloom import motion

folder = tempfile.mkdtemp()
env = streetloom.make(worlds=2, map="hills", cameras=None, vehicles=30, pedestrians=20, device="cpu")
drives = motion.record(env, seconds=12, seed=5)
print(motion.save(drives, folder, "waymo"), "scenarios")
drives[0].save(os.path.join(folder, "drive.xosc"))
env.close()
```

| Format | What is written |
|---|---|
| `waymo` | Waymo Open Motion Dataset: scenarios of 9.1 s, 1.1 s of them known, with map and light states, in a TFRecord |
| `argoverse2` | Argoverse 2 Motion Forecasting: 11 s, 5 s known, a folder with parquet and map for each, lanes cut into pieces of at most 25 m. Needs `pyarrow` |
| `openscenario` | an `.xosc` for each drive, with its road network |
| `osi` | a trace of OSI ground truth |
| `openlabel` | objects, actions and events of each drive |

`stride` sets how many seconds lie between the starts of two scenarios. Whole drives go to training or validation, so no drive is in both.

## Read a drive

```python
d = drives[0]
ego = d.tracks[0]                                 # the car itself is always the first
print(d, ego.x[:3], ego.speed.max())
people = [t for t in d.tracks if t.cls == "person"]
print(len(people), "people;", d.events)
```

Drive with your own policy: `motion.record(env, policy=f)`, or a `motion.Recorder(env)` whose `step` takes the place of `env.step`.

## Good to know

- Traffic comes from rules, not from recordings. It gives you rare situations in any number, and correct labels. The way real people drive is something only real data has.
- A city that repeats is unrolled, so nobody jumps from one edge to the other.

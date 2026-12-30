title: Hard cases
description: Data sets with nothing but the frames that networks get wrong. Hidden people, worn paint, night, far lights and more.

```bash
streetloom dataset make worn --case worn_lines --frames 500 --formats culane
```

```python
import os, streetloom, tempfile

out = os.path.join(tempfile.mkdtemp(), "hidden")
n = streetloom.hard.generate(out, "hidden_person", frames=3, formats=("coco",), width=640, height=360)
print(n, "frames")
```

It drives in traffic that brings the case about, and keeps only frames that show it. Every frame of every data set also says which cases it shows, under `cases` in `frames.jsonl`.

| Case | What each frame shows |
|---|---|
| `hidden_person`, `hidden_vehicle` | a person within 50 m, or a vehicle within 60 m, of which less than 40 % can be seen |
| `cut_vehicle` | a vehicle within 15 m, cut by the edge of the picture |
| `far_person`, `far_light` | a person beyond 50 m, a traffic light beyond 60 m |
| `crowd` | eight people or more |
| `child` | a child within 40 m |
| `lying` | somebody who has fallen, within 50 m |
| `worn_lines` | half or more of the road paint gone |
| `night` | somebody within 40 m in the dark |
| `wet` | rain, or a road still wet from it |
| `fog` | mist, with a vehicle between 20 and 80 m |
| `low_sun` | the sun near the horizon |

## Worn road paint

![The same street with new paint, and with 35, 70 and 100 per cent of it gone.](worn.webp)

```python
env = streetloom.make(cameras="front", worn_paint=(.2, .8), device="cpu")    # another amount at each start
env.reset(seed=1); print(env.worn())
env.set_paint(.5)                                                            # or at any time
env.close()
```

Labels do not change: a line of which little is left is labelled as if it were new, which is what lane detectors are asked to do.

## A case of your own

```python
from streetloom.hard import CASES, Case

def bus_ahead(row): return any(o["cls"] == "bus" and o["distance"] < 20 for c in row["cameras"] for o in c["objects"])
CASES["bus_ahead"] = Case("A bus within 20 m", bus_ahead, dict(vehicles=120))
```

`row` is what goes into [`frames.jsonl`](datasets#find-frames). `Dataset(..., keep=bus_ahead)` uses the same kind of function without a case.

To find what is hard for *your* driver, instead of what is hard in general, use the [failure search](find-failures).

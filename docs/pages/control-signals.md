title: Control signals
description: Outlines and lane maps for steering image and video generators, next to depth and classes.

Generators such as ControlNet or world models take a condition: a picture that says what goes where. The simulator gives these exactly and in step with each other.

```python
import streetloom

env = streetloom.make(map="region", cameras="front", width=640, height=360, device="cpu")
obs = env.reset(seed=0)

outline = streetloom.edges(obs["rgb"])                       # 255 on outlines, all worlds and cameras at once
lanes = env.lanes(radius=80)                                 # lines in the car's frame
drawn = streetloom.draw_lanes(env.camera_list[0], lanes)     # as that camera would see them, with any lens
plan = streetloom.lane_plan(lanes, size=512, reach=60)       # from above
env.close()
```

![Outlines from streetloom.edges.](edges.webp)

![The lane map as the camera would see it.](lanes.webp)

## Lane map

Each line is a dict with `kind`, `lane` and `points`, an array of forward, left and up.

| `kind` | What it is |
|---|---|
| `centre` | the middle of a lane |
| `divider` | between lanes of one direction |
| `middle` | between the two directions |
| `edge` | the outer edge of the lanes |
| `way` | a way through a junction |
| `crossing` | a pedestrian crossing |
| `stop` | a stop line |

Nothing hides the lines in `draw_lanes`. Where you need that, compare with `depth`.

## All of them at once

| Signal | From |
|---|---|
| Depth | `obs["depth"]` |
| Segmentation | `obs["semantic"]`, `obs["instance"]` |
| Surface direction | `obs["normal"]` |
| Motion | `obs["flow"]` |
| Outline | `streetloom.edges(obs["rgb"])` |
| Lanes and layout | `streetloom.draw_lanes`, `streetloom.lane_plan` |
| 3D boxes | `obs["boxes"]` with `streetloom.corners` and `streetloom.project` |
| Description | the questions and answers of a [dataset](datasets#formats) |

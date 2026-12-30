title: Labels
description: Boxes, masks, road paint, lanes, signs, lights and motion, in the layouts of the data sets that people know.

![One moment as road paint by type, lane lines, drivable area, panoptic classes, the HD map laid over it, and the same junction surveyed by laser.](labels.webp)

The simulator knows what everything is, so labels cost nothing and are exact. Choose the data set whose layout your code reads, and pass its name to [`Dataset`](datasets):

```python
import os, streetloom, tempfile

out = os.path.join(tempfile.mkdtemp(), "out")
env = streetloom.make(cameras="front", width=960, height=540, outputs=streetloom.dataset.OUTPUTS, device="cpu")
with env, streetloom.Dataset(out, env, formats=("culane", "bdd100k", "cityscapes"), every=20) as d:
    env.reset(seed=1)
    for _ in range(60): d.step()
```

```bash
streetloom dataset make out --frames 500 --formats culane,bdd100k,cityscapes
```

Each format lies in a folder of its own name, with the file names, class numbers and units of the original.

## By task

| Task | `formats=` |
|---|---|
| Objects in pictures | `coco`, `yolo`, `voc`, `kitti`, `bdd100k`, `openlabel` |
| Instances | `coco`, `yolo_seg`, `cityscapes`, `mapillary`, `bdd100k` |
| Semantic classes | `cityscapes`, `mapillary`, `bdd100k`, `maps` |
| Panoptic | `coco_panoptic`, `cityscapes` |
| Road paint | `bdd100k`, `mapillary` |
| Lane lines | `tusimple`, `culane`, `llamas` |
| Drivable area | `bdd100k`, `kitti_road` |
| Traffic signs | `gtsdb`, `gtsrb`, `tt100k`, `mtsd` |
| Traffic lights | `bosch_lights`, `lisa_lights` |
| Tracking | `mot`, `kitti_tracking`, `bdd100k` |
| 3D objects | `kitti`, `nuscenes`, `mmdet3d`, `openlabel` |
| Lane topology | `openlane` (OpenLane-V2) |
| Optical and scene flow | `kitti_flow`, `scene_flow` |
| Video, questions and answers | `video`, `vqa` |

For occupancy see [voxels](voxels), for motion forecasting [recorded drives](motion).

`kitti`, `kitti_tracking`, `kitti_road`, `kitti_flow` and `llamas` need cameras without distortion. `scene_flow` needs a LiDAR. What else is missing is said when the data set is opened.

## Where data sets disagree

Labels of the same line differ between data sets. TuSimple and CULane draw a lane line on where a car hides it. Some mark the middle of the paint, others its edge. Each format follows its original; `convention` changes that for all of them:

```python notest
streetloom.Dataset("out", env, ("culane",), convention=dict(line="inner", hidden=False))
```

| Key | Values |
|---|---|
| `line` | `"middle"`, `"inner"` (towards the car) or `"outer"` edge of the paint |
| `hidden` | whether a line goes on behind what hides it |

## Lanes and paint without files

`streetloom.roads` gives the same labels for the current picture:

```python
import streetloom
from streetloom import roads

env = streetloom.make(cameras="front", width=960, height=540, outputs=("rgb", "depth", "semantic"), device="cpu")
obs = env.reset(seed=3)
camera, view = env.camera_list[0], env.map.around(env.world(0).ego, 80)
depth, classes = obs["depth"][0, 0], obs["semantic"][0, 0]

paint = roads.mark_image(camera, depth, classes, view)    # for each painted pixel its marking in view["marks"], else -1
area = roads.drivable(camera, depth, classes, view)       # 1 the own lane, 2 lanes one can change to
for line in roads.lane_lines(camera, view, depth):
    print(line["style"], line["color"], line["side"], len(line["uv"]), "points")
env.close()
```

Lines have their type: solid, dashed, double, or solid on one side and dashed on the other. Crosswalks, stop lines and arrows are kinds of their own.

## A format of your own

A format is a class with the methods `picture`, `frame`, `scene` and `finish`, of which each is optional. Register it by name:

```python
from streetloom import labels

class Speeds(labels.Writer):
    name = "speeds"
    def frame(self, f): self.text(f"{f.row['frame']}.txt", f"{f.row['ego']['speed']}\n")

labels.WRITERS["speeds"] = Speeds
```

## Good to know

- Boxes of `mot`, `kitti` and `kitti_tracking` reach over what is hidden, as in the originals. Those of `coco` hold what can be seen.
- Signs and lights that show their back are left out where the original does so.
- In `kitti_flow` and `scene_flow` everybody moves as a rigid body, also the legs of people. `kitti_flow` has no right picture; its disparities are for a camera 0.54 m to the right.
- `tusimple` writes the labelled frame of each clip, not the nineteen before it.

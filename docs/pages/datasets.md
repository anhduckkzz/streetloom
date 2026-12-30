title: Datasets
description: Labelled data in the formats that training code already reads, and a way to find the frames that matter.

## Without code

```bash
streetloom dataset make out --map region --frames 500 --formats coco,yolo,vqa --scenario all --weather random
streetloom dataset find out --class person --nearer 15 --weather rain
```

`streetloom dataset make --help` lists the options. For runs that you want to repeat, use a [configuration file](configuration).

## From Python

```python
import os, streetloom, tempfile

out = os.path.join(tempfile.mkdtemp(), "out")
env = streetloom.make(map="region", cameras="front", width=640, height=360, outputs=streetloom.dataset.OUTPUTS,
                      scenario="all", weather="random", max_steps=100, device="cpu")
with streetloom.Dataset(out, env, formats=("coco", "yolo", "vqa"), every=10) as d:
    env.reset(seed=1)
    for _ in range(60): d.step()                     # as env.step; every tenth step is written
env.close()
```

`d.step(actions)` lets your own driver drive. A folder that already holds a dataset is refused.

## Formats

| Name | Contents |
|---|---|
| `coco` | boxes, masks (RLE), track, distance, speed, visible share, 3D box |
| `yolo`, `yolo_seg` | boxes or outlines for Ultralytics, with `data.yaml` |
| `kitti` | 3D labels, calibration and LiDAR. Only cameras without distortion |
| `nuscenes` | the tables of nuScenes v1.0 with all cameras and the LiDAR |
| `mmdet3d` | the same, and the info files that [MMDetection3D](mmdetection3d) reads |
| `video` | an mp4 for each scene and camera |
| `vqa` | questions with answers about pictures and scenes, in the layout of LLaVA |
| `maps` | depth, classes and instances as PNG |

Twenty-one more follow well-known data sets: Cityscapes, BDD100K, Mapillary Vistas, Pascal VOC, MOTChallenge, TuSimple, CULane and others. [Labels](labels) lists them by task.

Several can be written at once, from the same pictures.

Two objects from a `vqa` file:

```json
{"from": "human", "value": "What should the car do next, and why?"}
{"from": "gpt", "value": "Brake: a child is on the road ahead."}
```

Answers follow from what the simulator knows, and nothing is asked about things that can hardly be seen.

## Scenes and splits

A scene is what one world does from one start to the next. Whole scenes go to `train` or `val`, so no scene is in both. `val=.2` keeps a fifth for validation.

## Find frames

`frames.jsonl` is always written, and holds everything known about each frame. `Frames` searches it:

```python
frames = streetloom.dataset.Frames(out)
near = frames.find(classes=("person", "bicycle"), nearer=20)
rain = frames.find(weather=("rain", "storm"), light="red")
odd = frames.find(where=lambda row: row["ego"]["speed"] > 10 and len(row["cameras"][0]["objects"]) > 5)
[row["cameras"][0]["file"] for row in near[:5]]
```

| Argument | Meaning |
|---|---|
| `classes`, `at_least` | what must be there, and how many |
| `nearer`, `farther`, `visibility`, `moving` | distance in metres, visible share, whether it moves |
| `weather`, `light`, `scenario`, `split`, `camera` | names, one or several |
| `event` | something that happened since the frame before, such as `hit_person` |
| `speed` | least and most speed of the car |
| `where` | a function of your own |

## Train on it

::: cards
- [Perception models](models) Which format suits which task, and how known networks do.
- [PyTorch](pytorch) A dataset for your `DataLoader`.
- [MMDetection3D](mmdetection3d) From the command to the config.
:::

## Good to know

- The visible share is an estimate: visible pixels against what such an object usually fills of its outer rectangle.
- The nuScenes tables were read with the official devkit 1.2, and its LiDAR points lie in its boxes.
- With [neural rendering](neural-rendering) you can write repainted pictures yourself; the labels fit.

title: Perception models
description: Train, test and compare detectors, segmentation and depth networks on data from the simulator.

![Boxes in the picture, and the same objects as boxes in space.](boxes_2d_3d.webp)

Streetloom gives a label for every pixel and every object, in 2D and in 3D. You can read them from files in a known format, or directly from the observations without writing anything.

| Task | Format for files | Directly in `obs` |
|---|---|---|
| Object detection | `coco`, `yolo` | `boxes`, columns `x0` to `y1` |
| Instance segmentation | `coco` with masks, `yolo_seg` with outlines | `instance` |
| Semantic segmentation | `maps` | `semantic` |
| 3D detection | `mmdet3d`, `nuscenes`, `kitti`, `box3d` in `coco` | `boxes`, columns `x` to `yaw` |
| Depth | `maps`, 16 bit PNG | `depth`, in metres |
| Tracking | `track_id` in `coco` | `id` in `boxes` |

## Choose your framework

::: cards
- [PyTorch](pytorch) Datasets for a `DataLoader`, from files or straight from the simulator.
- [MMDetection3D](mmdetection3d) LiDAR and camera detection in 3D, with the info files already made.
- [ONNX, TensorRT and OpenVINO](model-formats) Run and write networks in the format in which you ship them.
- [Datasets](datasets) All formats, and how to find the frames that matter.
:::

## Train a detector

```bash
pip install ultralytics
streetloom dataset make data --frames 1200 --formats yolo --scenario all --weather random
yolo detect train data=data/data.yaml model=yolo11n.pt epochs=20
```

`examples/yolo.py` does the same from Python and reports the accuracy on scenes that the detector has not seen. `--masks` trains on outlines.

We trained on 950 pictures and tested on 250 pictures of other scenes, on an RTX 4060 Laptop:

| Starting point | Rounds | mAP50, all 8 classes |
|---|---|---|
| `yolo11n.pt`, trained on photographs | 20 | 0.54 |
| `yolo11n.yaml`, untrained | 25 | 0.14 |

Start from trained weights unless you have many more pictures. The score includes small and half hidden objects.

::: note
Ultralytics is licensed under AGPL-3.0. Check that this suits your product.
:::

## Test a network that already exists

These networks learned from photographs only and were not trained on the simulator.

### Detection

![What YOLO11m finds in the rain, after learning from photographs only.](yolo_rain.webp)

YOLO11m on the same 250 pictures:

| Class | AP50 |
|---|---|
| Vehicles | 0.95 |
| Bicycles | 0.76 |
| People | 0.72 |
| Traffic lights | 0.71 |

Cars, trucks and buses count as one class. Objects lower than 20 pixels or mostly hidden were left out.

### Segmentation

`examples/segmentation.py` compares DeepLabV3 of torchvision with the exact classes, up to 40 m away:

| Class | IoU |
|---|---|
| Car, truck, bus | 0.69 |
| Person | 0.60 |
| Bicycle | 0.49 |

### Depth

![The camera, the exact depth, and what Depth Anything V2 guesses. Near is bright.](depth_guess.webp)

`examples/depth.py` compares Depth Anything V2 (small, metric, outdoor) with the exact depth, up to 80 m away:

| Prediction | Mean error | Within 25 % |
|---|---|---|
| As it comes | 40.9 % | 17.6 % |
| Scaled to fit each picture | 10.4 % | 84.9 % |

The shape of the scene is right and the scale is not. The likely reason is the focal length, which differs from that of the pictures it was trained on.

### Your own network

A picture is `obs["rgb"][world, camera]`: height by width by RGB, 8 bit. With `device="cuda"` it is a PyTorch tensor that stays on the GPU. For networks in a file, see [ONNX, TensorRT and OpenVINO](model-formats).

## How boxes are defined

- A 2D box encloses the visible pixels of one object.
- A 3D box has a centre, a length, a width, a height and a yaw, in the frame of the car. Dataset formats convert it to their own convention.
- The box of a traffic light holds the housing only, without the post or the arm. A post with two lights gives two boxes.

Draw 3D boxes into a picture:

```python
import streetloom

env = streetloom.make(cameras="front", width=640, height=360, outputs=("rgb", "boxes"), device="cpu")
obs = env.reset(seed=1)
boxes = obs["boxes"][0, 0]
boxes = boxes[boxes[:, 1] > 0]                                                      # empty rows have class 0
points, seen = streetloom.project(env.camera_list[0], streetloom.corners(boxes))    # 8 corners of each box, in pixels
env.close()
```

## What to expect on real roads

A network that has only seen the simulator performs worse on photographs. Mix in real pictures, or start from weights that were trained on them. [Neural rendering](neural-rendering) narrows the gap in some respects.

title: Changelog
description: What changed between versions.

## 0.2.0

**Install and connect**

- One Python package, on Windows and Linux, with the library inside. `streetloom download city` fetches the city.
- Renders on Linux without a display or a Vulkan loader, tried on Colab and Kaggle.
- The command `streetloom`, configuration files, `streetloom.connect` for simulators on other machines, an MCP server for AI assistants, and plugins.
- Gymnasium environments.

**What if, and finding failures**

- `env.save`, `restore` and `branch` keep a moment of a world and continue it in others. `env.what_if` compares ways to go on. See [What if](what-if).
- `streetloom.search` looks for the situations in which a driver crashes and measures how late each crash could still be avoided. See [Find failures](find-failures).

**Data and models**

- Each traffic light has a box and a number of its own, in 2D and 3D, in `instance` and for LiDAR. Until now the two lights of a post shared one box that held the space between them.
- [Perception models](models): examples and results for YOLO, DeepLabV3 and Depth Anything.
- [PyTorch datasets](pytorch) from files or straight from the simulator.
- The dataset format `mmdet3d` for [MMDetection3D](mmdetection3d).
- `streetloom.models` and `streetloom export` run and write [ONNX, TensorRT, OpenVINO and TorchScript](model-formats).
- Fixed: LiDAR points in the formats `kitti` and `nuscenes` were shifted by the place of the sensor. Write such datasets again.

**World**

- The region map: motorway, tunnel, bridges, ferry, suburbs, farmland and dirt roads.
- OpenStreetMap files.
- 18 scenarios with surprises and accidents. People and cyclists fall. Collisions by mass.
- Cyclists come off by physics: they let go, put out an arm and a foot, land on their side, slide, and lie apart from the bicycle. This also works in the country, where no pedestrians live.
- People on foot fall by physics too, when they stumble and when a car hits them, and get up from where they lie.
- Fixed: LiDAR and ray-traced shadows missed cyclists and anybody lying on the road. Record such LiDAR data again.
- Less video memory: the poses of a person share what is the same in all of them, and LiDAR keeps smaller shapes. Images and points are unchanged.
- Fixed: drivers could overlook somebody lying across the road beside the middle of the lane.
- Where roads lie over each other, cars and people placed by a scenario stand on the level of the ego. Until now they could float above an underpass.
- A model of tyres, engine and gearbox for the own car.

**Sensors and data**

- Rigs of nine known cars. Voxels. Optical flow, normals, events and boxes. Radar and several LiDARs.
- Lens models, exposure, noise, motion blur, flare and raindrops.
- Neural rendering with three networks, and less flicker.
- Outlines and lane maps.
- Datasets in COCO, YOLO, KITTI, nuScenes, video and questions with answers, and a search over them.
- Recording and replay.

## 0.1.0

First release: city, traffic, cameras, LiDAR and many worlds on Windows.

title: Changelog
description: What changed between versions.

## 2.1.0

Labels, HD maps and standards. Programs written for 2.0.0 run unchanged, and the city data stays the same.

**Labels**

- Twenty-one new formats for objects, areas, road paint, lanes, signs, lights, tracking, lane topology, optical flow and scene flow. See [Labels](labels).
- `streetloom.roads`: paint by type, lane lines, lanes and drivable area for the current picture.
- `streetloom.hard` makes data sets of nothing but hard cases. `worn_paint` wears off road paint. See [Hard cases](hard-cases).
- `streetloom.quality` and `streetloom check` measure labels that others made. See [Check labels](check-labels).

**Maps and standards**

- `env.map`: the HD map as data. It saves as Lanelet2, OpenDRIVE and GeoJSON, and Lanelet2 maps can be driven. See [HD maps](hd-maps).
- `streetloom.pointmap` surveys a map by LiDAR, as `.las`, `.pcd` or `.ply` and as pictures from above.
- Drives without pictures as Waymo Motion, Argoverse 2, OpenSCENARIO, OSI and OpenLABEL. See [Recorded drives](motion).
- OpenSCENARIO files can be played, OpenCRG surfaces read and written. See [Standards](standards).

**Live window**

- Instances, panoptic classes, motion and surfaces as pictures, 3D boxes, a lane map, and the LiDAR as a point cloud to turn round.
- The picture is drawn with the pixels of the window, up to 4K. It used to be drawn at 1600 x 900 and enlarged, which looked blurred in full screen.
- Less motion blur, and a little sharpening as in the processor of a camera.

**Pictures**

- `env.fly_to` puts a camera anywhere in the city, and `env.look` takes a picture without moving time. See [Cameras](cameras#from-outside).
- Hedges have leaves. They used to be blocks.
- Seen from high above, the haze is even and no longer thicker on the side of the sun.
- Surfaces seen at a flat angle, such as the road ahead, keep more detail: textures are filtered with 16 samples along the road instead of 8.

**Command line and assistants**

- New commands `map`, `motion` and `check`, and `--case` and `--worn-paint` for `dataset make`. New MCP tools `check_labels`, `export_map` and `wear_road_paint`.

**Fixed**

- White lines at the edge of a road lay half under the kerb. They now lie on the asphalt.
- The back of a traffic sign showed its text mirrored. It is bare metal now.

## 2.0.0

The city looks different: light, streets, trees, people and cars were all redone. Programs written for 0.2.0 run unchanged, but the same seed gives another drive. Run `streetloom download city` once more; it fetches only the 214 MB that are new.

**Pictures**

- `quality="photo"` follows light over several surfaces, for stills and test sets. See [How light is worked out](weather#how-light-is-worked-out).
- `"fast"`, the default, uses rays for corners, contact shadows and the soft edge of the sun's shadow. `"light"` is close to how it was before. On an RTX 4060 Laptop, six cameras of 1280 x 720 take about 66 ms in `fast` and 38 ms in `light`; 0.2.0 took 35 ms.
- Whole cameras by name: `look="machine"`, `hdr`, `ccd`, `log`, `phone`, `action`, `dashcam`, `cinema`. New settings `soft`, `fringe`, `bayer`, `sharpen`, `jpeg` and `glare`. See [Cameras](cameras#a-whole-camera-by-name).
- Asphalt with cracks, patches and tar, kerbs of stone, dirt on walls, uneven window panes, flakes in car paint.
- Ten species of trees with real leaves, parks with blades of grass, six new kinds of house front.
- People wear clothes that hang and fold as they walk, with hair in strands, shoes and glasses.
- The lights of a city brighten the night sky from below.
- `own_car=True` shows the car that is driven, for cameras that look at it from outside.
- In the window, the view of the driver shows the bonnet of the own car.

**Traffic**

- Cyclists ride in ordinary traffic, not only in scenarios. `cyclists` sets how many.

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

title: Changelog
description: What changed between versions.

## Unreleased

- `ignore_lights`: a car that ignores red lights no longer slows down for them. It used to brake from 60 metres on and to drive on only shortly before the line, also the ego and the cars of `red_light_runner`, `t_boned`, `rear_ended` and `sideswiped`. These scenarios run differently from 3.2.1.
- Traffic lights look like real ones to a camera. The lenses measure 30 cm, as their heads are made for, instead of 21 cm. Red was bleached to pink and green to mint; both now have the colours that cameras in cars record by day. The asset pack stays the same.

## 3.2.1

Faults found by driving the simulator with published models and by checking its files with the official tools. Programs written for 3.2.0 run. Datasets made with 3.2.0 should not be mixed with new ones: frames, LiDAR points, vehicle classes and OpenLane-V2 files have changed as noted below. The city data stays the same.

- Tools: a car that was steered by hand or along a path into the next lane now belongs to that lane. Before, it was reported as off its old one, and the task `change_lane` could not be achieved that way.
- Tools: `go_to` a lane or place beside the car changes lanes and goes on ahead. Before, the destination could lie behind the car.
- Tools: a single name may stand for a list, as in `until="arrived"`.
- `world.ego.find_lane()`, for policies that change lanes. Without it nothing differs from 3.2.0.
- A car steered from outside, by actions or along a path, stays on its road under a bridge. At about fifteen places of the map `region` it was lifted to half the height of the bridge and reported as off the road. The built-in driver was not affected.
- `pilot.track` with `dt`: points behind the car no longer count as a way to go. A car that had rolled a few centimetres past the place to stop at used to speed up again.
- Machines with several NVIDIA cards: the simulator draws on the card that PyTorch uses, or on the first of `CUDA_VISIBLE_DEVICES`; `device="cuda:1"` names one. Before, it always drew on the first card. A process for the second card could not use `device="cuda"`, and could not make a second simulator at all.
- `streetloom.cloud(obs, env.lidars)` joins the scans of several LiDARs into one cloud in the frame of the car.
- `connect` gives an environment that knows its `lidars`, `radars`, `width` and `height`, as a local one does.
- `voxels=dict(own_car=True)` puts the car that is driven into the grid. It is still left out unless asked for.
- `examples/agent.py` works with APIs in the style of OpenAI.
- Files checked with the original tools of each format, not only with our own:
  - Lanelet2: the library now lets vehicles use the lanelets. The tag was `participant=vehicle`, which it reads as nobody; it is `participant:vehicle=yes`.
  - OpenDRIVE: roads with one direction keep their left pavement. Without it, 6 of the 46 crosswalks of `region` were gone when a saved map was opened again.
  - OpenDRIVE: the corners of crosswalks are given by metres from their middle (`cornerLocal`), which more tools read.
  - OpenDRIVE: lanes meet at junctions within 1 cm. Their edges were up to 13 cm apart (38 cm where roads of different width meet), which the quality checker of ASAM reports as gaps. Files are also about a sixth smaller.
  - Lines that are solid on one side and dashed on the other: a Lanelet2 map was read with the sides swapped, and a saved OpenDRIVE file allowed a change of lanes from neither side.
- `kitti_flow`: flow and disparity of the first picture were made from the depth of the second one, with `device="cpu"`. They were wrong; make such data again.
- `nuscenes`, `mmdet3d`, `openlane`: the frames are those of the real recordings. The LiDAR had x forward instead of to the right, and the origin of the car lay in its middle instead of below the rear axle. The files agreed with themselves, so the official tools found nothing; but a network that learned from the real nuScenes saw our world turned by 90 degrees. Do not mix files made before and after.
- `openlane`: a lane could have the same number as a light or sign, which the official score refuses. Lanes count from 10,000,000 now.
- LiDARs that are turned (`yaw`, `pitch`, `roll`): the scans were always in the axes of the sensor, as they are now, but the documentation said those of the car, and `kitti`, `kitti_tracking`, `scene_flow`, `openlabel` and point maps took them so. Points of a turned LiDAR stood in the wrong place there. The rows of a dataset give the `rotation` of each LiDAR now.
- Tasks: the route in the first observation after `start_task`, and after `go_to`, leads to the goal. Until the first step had passed it was still the way the car would have gone without it, also for a policy in `streetloom.tasks.evaluate`.
- OpenLane-V2: centre lines have 201 points each. They had one per metre, and the official preparation for validation, which takes every twentieth, left a single point of short lanes.
- HTTP: a refused call always gets its reason. When the arguments were long, or the call was of the wrong kind, the connection was often cut first.
- LiDARs that see all round begin their turn behind the car. They began straight ahead, so with `sweep` the seam between the start and the end of a turn cut through the car in front. The rigs `nuscenes`, `nuplan` and `argoverse2` begin where the real ones do, and both LiDARs of Argoverse 2 turn to the right. The order of the points in a scan is another one: `streetloom.layout` tells it.
- Labels: pick-ups, `minitruck` and `parcel` are trucks and `shuttle` is a bus, as in nuScenes. They were cars in pictures, while motion data had some of them as trucks and buses. In motion data `minibus` is a van now.
- `nuscenes`, `mmdet3d`: boxes of vehicles leave the side mirrors out, as the rules of nuScenes ask. They were 0.2 to 0.4 m too wide.
- Worn road paint is as worn as the number says. At .5 only a quarter of the paint used to be gone, at .35 an eighth. Pictures with `worn_paint` look different from before.
- Labels call nobody `lying` who has only begun to fall and still stands.
- The hard case `crowd` walks with more people, so that it finds crowds in the city too.
- `reward="lawful"`: as the default, but metres gained above the speed limit count against the car. The default does not know the limit.
- Actions of a wrong shape or with nan or infinite numbers are refused, and the error says what is expected. A whole row of nan still hands that world to the built-in driver in `env.step`, but not in the Gymnasium environments: there a network that had diverged used to be driven, and well, by the built-in driver.
- Tools: `find_frames` and `check_labels` name the datasets there are if the one asked for does not exist, and a seed below 0 is refused.
- Sensor rigs, checked against real recordings. Pictures and points of these four differ from 3.2.0:
  - `ncore` has the cameras and the LiDAR of a Hyperion 8.1. Before, they were those of the older Hyperion 8, whose horizon lies about 200 pixels higher in the 120 degree cameras.
  - `pandaset`: all cameras were turned 1.7 degrees to the right and sat 17 cm too high, and the pictures had a distortion that the published ones do not have.
  - `waymo` has the distortion of its lenses, up to 25 pixels in the corners.
  - `nuplan`: places and beams of the LiDARs are measured, no longer guessed, and everything sits 9 cm lower.

## 3.2.0

Made for agents. Programs written for 3.1.0 run, unless they use OpenCRG. The same seed gives the same drive and pictures, except through the tools where noted below. The city data stays the same.

**Functions for agents**

- `streetloom.tools`: every ability as a function with a description and a JSON Schema, checked arguments, and errors that say what to change. `schemas` writes them for the APIs of language models, `Session` calls them, also in a simulator that your program has made. See [Agents and function calling](agents).
- The MCP server offers all of them, with guides as resources and prompts to begin with. New are `go_to`, `set_driver`, `follow_path`, `road`, `find_actors`, `events`, `set_light`, `stage`, `slippery`, `batch`, `history`, `status`, `start_task`, `task_status` and `find_failures`. `--groups` offers fewer.
- `streetloom api` serves the same over HTTP with an OpenAPI description, and `streetloom call` calls one from a shell. See [HTTP API](http-api).
- `drive` holds a speed, drives backwards, and stops early at an event. `look` also shows the car from behind and from above.
- Crashes come as events that name the other one, the speed of the impact and the side. Lanes changed and left are events too.
- `streetloom.tasks`: goals with a time limit and a score, for policies and for agents. See [Tasks and scores](tasks).
- `streetloom skills` and `AGENTS.md`: guides for coding agents.
- `start` with the same map, size and cameras takes moments instead of seconds.
- Through the tools, worlds with fewer than 16 vehicles or pedestrians keep room for more, so `place` works in an empty world. Which ones drive there for a seed has changed.

**Python**

- `world.set_light`, `world.light` and `world.light_ahead`: traffic lights that obey. See [Traffic lights](traffic#traffic-lights).
- `tune`, `brake`, `go_on` and `change_lane` also for the car itself under the built-in driver, and `reverse`. See [The built-in driver](driving#the-built-in-driver).
- `streetloom.pilot.track` turns points into throttle and steering.
- `env.show_own_car` for views from outside.
- Tasks are a kind of plugin.

**Removed**

- `streetloom.opencrg`. The simulator never drove on these surfaces, so the files said nothing about its roads. Everything else from 3.1.0 is still there.

## 3.1.0

More traffic, damage that shows, and real buildings. Programs written for 3.0.0 run. The same seed gives another drive and other pictures. The city data stays the same.

- Crashes leave dents, scraped paint and broken lamps. Pictures, masks, depth, LiDAR and later collisions share the dented shape. See [Collisions](traffic#collisions).
- Wheels trail mist on wet roads and throw water aside in puddles, higher and wider the faster they go. A LiDAR with `air` gets echoes from both.
- Hard crashes leave pieces on the road.
- Old tyre marks are gone from the roads.
- Close up, lamps have reflectors and projectors behind their glass, tyres have ribs and lettering, and reflections on bent paint are calm.
- 60 kinds of vehicles instead of 28, all drawn anew: saloons, hatchbacks, estates, off-roaders, pick-ups, vans, buses and trucks, with a police car, an ambulance, a fire engine and a refuse truck. The old names stay, with new shapes and slightly other sizes. See [Vehicles](traffic#vehicles). The same seed gives other traffic than in 3.0.0.
- Motorbikes and scooters ride in traffic, with riders in helmets who come off in a crash. `motorbikes` sets how many. They are class 18, `motorcycle`, in masks, boxes and every export format that knows them; in COCO and YOLO files they get the next free number, 9 and 8, and the others keep theirs.
- The finest shapes of vehicles and people wait in main memory until a camera comes near. Six cameras need about 95 to 190 MiB less on the GPU, with the same pictures.
- `width` of a vehicle is the width of its body. Before, it was about 12 cm too small for cars.
- Paint reflects the sky and the street as before, but no longer every line and crack of the road.
- A driver who cannot stop in time runs into the car ahead. Before, the two could end up inside each other.
- Pictures of rain, crashes and cars close up differ from 3.0.0.
- `streetloom.pointmap.build` leaves out what the LiDAR sees through the panes of its own car, where the road is mirrored below itself.
- A map from OpenStreetMap, or any map file that says where it lies, keeps its true latitude and longitude when `env.map.save` writes it. Before, it was put at 49, 8.4 unless you gave an `origin`.
- The credit that OpenStreetMap asks for goes into every saved Lanelet2, OpenDRIVE, GeoJSON and JSON file.
- `env.map.place` and `env.map.credit` give both to your program.
- Maps from OpenStreetMap show the real buildings, with their outline and height and invented fronts, where the file has enough of them. `houses` chooses. Any OpenDRIVE file can carry buildings too. See [Real buildings](maps#real-buildings).
- Large maps open faster.
- A bridge pier is no longer felt by cars on the low end of the ramp above it.
- The sky meets the land without a hard line at the horizon.

## 3.0.0

Sensors and physics. Programs written for 2.1.0 run, but realistic sensors and the car you drive give other numbers; see the end of this list. The city data stays the same.

**LiDAR**

- Pulses have a width, echoes run together or come back as two, wet roads and glass make ghosts, and the sensor sees the car it stands on.
- Each beam points a little to the side, as in the real devices, for five known layouts. `streetloom.layout` tells ring, column, echo and time of each point.
- New settings `aside`, `near`, `divergence`, `returns`, `own_car`, `multipath`, `stray`, `resolution` and `jitter`. See [LiDAR and radar](lidar-radar#realism).

**Radar**

- Ghosts by way of metal and walls, wheels and legs with a speed of their own, false points, limited resolution.

**Motion and position**

- `inertial`, `gnss` and `wheels`: sensors with the drift, noise and gaps of real ones. See [Motion and position](vehicle-sensors).

**Cameras**

- `readout` for a rolling shutter. The looks `phone`, `action` and `dashcam` have one.

**Physics**

- The car you drive has four springs, and wheels that turn, lock and spin on their own. `driver_aids=False` switches off the brakes' and the stability control.
- Gravel and grass hold less and shake the car. Fast tyres swim in heavy rain.
- Cars and lorries roll over.

**Situations**

- `t_boned`: the other car comes along its own lane of the crossing road and runs the red light while yours has green. The two meet in the middle of the junction.
- Children and pedestrians start from a real kerb between junctions, where nothing parked blocks the way. The van that hides the child stands in the parking lane.
- Whoever fell and gets up walks on to where they were going. Before, they could stay in one place.

**Live window**

- Key 8 shows the LiDAR as it scans, ring by ring. The gathered map moved to key 9.

**What gives other numbers**

- LiDARs and radars by name, with `real=True` or in a rig. `lidar=True` is exact as before.
- `os1_128` covers 21.2 degrees up and down.
- Cars driven by actions with `tyres=True`, by a few percent in ordinary driving.
- The situations `t_boned`, `person_steps_out`, `child_runs_out`, `children_play` and `person_falls`.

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

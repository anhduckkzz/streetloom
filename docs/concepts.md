# Concepts

> The few ideas that everything else is made of.

## An environment holds worlds

`streetloom.make(worlds=16)` gives one environment with 16 independent worlds. They share the map and the graphics card. Each has its own car, traffic, weather and clock. Everything you pass in or get back has the world as its first dimension, also when there is only one.

The car that you drive is called the ego.

## Time passes in steps

`step` moves all worlds by `dt` seconds, 0.05 unless you say otherwise, and then draws. Between two calls nothing happens, however long your program thinks. There is no clock to keep up with and no separate synchronous mode.

```python
import streetloom

env = streetloom.make(worlds=2, cameras="front", width=320, height=180, device="cpu")
obs = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([[0.5, 0.0], [-1.0, 0.0]])   # one row for each world
```

`step(images=False)` skips drawing, for steps whose pictures nobody needs.

## Actions, or none

An action is `[acceleration, steering]`, each from -1 to 1. Positive steering turns left, negative acceleration brakes. Without an action the built-in driver follows the route and the rules, which makes it easy to collect data or to start an episode from a car that already moves.

## Observations are a dict

Pictures, range sensors and vectors arrive together. [Observations](observations) lists all shapes and units.

::: warning
Pictures are views on the simulator's own memory, and the next step overwrites them. Use `.copy()` or `.clone()` for what you want to keep. Do not read a view after the environment is closed.
:::

## The frame of the car

Unless a page says otherwise, positions are in metres in the frame of the car: x forward, y to the left, z up. Angles are in degrees when you set something and in radians in observations. Speeds are m/s.

## Seeds

`reset(seed=5)` always starts the same episode: the same street, traffic, weather and scenario. Every world draws its own from it. When an episode ends, the world goes on to the next one of its own sequence. The same actions then give the same pictures, bit for bit on the same GPU and driver.

## Names

Wherever a map, scenario, weather, reward, sensor, network or camera rig is expected, you can give its name. The names are the same in Python, in configuration files, on the command line, over the network and in MCP. This lists them:

```python
streetloom.plugins.catalog()["weather"]
streetloom.plugins.names("scenario")
env.close()
```

Kind Names scenario hard_brake, sudden_stop, cut_in, person_steps_out, child_runs_out, children_play, person_falls, cyclist_falls, cyclist_swerves, broken_down, black_ice, red_light_runner, traffic_jam, pile_up, rear_ended, sideswiped, wrong_side, t_boned, all, accidents, surprises reward default, progress, comfort, lawful sensor bev, imu, inertial, gnss, wheels network natural, cityscapes, vistas rig nuplan, argoverse2, waymo, ncore, nuscenes, kitti360, pandaset, pccr_r1, pccr_r9 map city, hills, region task reach_destination, turn_left, turn_right, red_light, change_lane, stop_at_point, hard_brake, sudden_stop, cut_in, person_steps_out, child_runs_out, children_play, person_falls, cyclist_falls, cyclist_swerves, broken_down, black_ice, red_light_runner, traffic_jam weather clear, morning, cloudy, sunset, mist, night, rain, night_rain, after_rain, storm, random lidar vlp16, hdl32, hdl64, os1_128, at128 radar front, corner outputs rgb, depth, semantic, instance, normal, flow, events, boxes cameras surround, front dataset_formats coco, yolo, yolo_seg, kitti, nuscenes, mmdet3d, video, vqa, maps, voc, cityscapes, coco_panoptic, bdd100k, mapillary, mot, kitti_tracking, kitti_road, tusimple, culane, llamas, gtsdb, gtsrb, tt100k, mtsd, bosch_lights, lisa_lights, openlane, openlabel, scene_flow, kitti_flow hard_cases hidden_person, hidden_vehicle, cut_vehicle, far_person, far_light, crowd, child, lying, worn_lines, night, wet, fog, low_sun vehicles sedan, coupe, hatch, wagon, suv, mini, taxi, pickup, van, minibus, truck, bus, crossover, esuv, bigsuv, offroad, compact, hothatch, fastback, saloon, classic, boxy, mpv, panel, kei, minitruck, school, box, commuter, supermini, softroader, executive, notchback, police, esedan, liftback, micro, cityev, retro, tallwagon, estate, allroad, smallsuv, coupesuv, longsuv, trail, familyvan, cab, singlecab, longbed, highroof, shuttle, ambulance, parcel, coach, flatbed, tipper, garbage, tanker, fire, motorbike, motorbike_woman, scooter, scooter_woman, cyclist, cyclist_woman, cyclist_child

Your own functions get names through [plugins](plugins). A name that does not exist is answered with the nearest that does.

title: Sensor rigs
description: The cameras, LiDARs and radars of nine known cars, by name, with their places, angles, lenses and sizes.

```python
import streetloom

env = streetloom.make(rig="nuscenes", rig_scale=.5, device="cpu")
obs = env.reset(seed=0)
[c["label"] for c in env.camera_list]       # CAM_FRONT, CAM_FRONT_RIGHT, ...
env.close()
```

A network trained on one of these datasets can be tested here without changing how it reads its input.

| `rig=` | Cameras | LiDARs | Radars | Video memory |
|---|---|---|---|---|
| `nuplan` | 8 of 1920 x 1080 | 5 | | 901 MiB |
| `argoverse2` | 9 of 2048 x 1550 | 2 | | 1071 MiB |
| `waymo` | 5 of 1920 x 1280 or 886 | 5 | | 779 MiB |
| `ncore` | 7 of 1920 x 1080 | 1 | 5 | 920 MiB |
| `nuscenes` | 6 of 1600 x 900 | 1 | 5 | 712 MiB |
| `kitti360` | 2 of 1408 x 376, 2 fisheyes of 1400 x 1400 | 2 | | 612 MiB |
| `pandaset` | 6 of 1920 x 1080 | 2 | | 889 MiB |
| `pccr_r1`, `pccr_r9` (truck) | 8 and 7 of 1280 x 720 | 1 | | 634 and 654 MiB |

## Change one

`rig_scale=.5` halves the width and height of the pictures. What else you give replaces that part, so `make(rig="waymo", lidar=None)` has no LiDAR. For more, take the dict:

```python
settings = streetloom.rig("waymo", scale=.25)
settings["cameras"] = settings["cameras"][:3]
settings["lidar"] = None
env = streetloom.make(**settings, device="cpu")
env.close()
```

## Where the numbers come from

From one published calibration of each dataset. Cars of the same fleet differ by centimetres and tenths of a degree. What the calibrations leave out was measured in the published recordings: the places and beams of nuPlan's LiDARs, and how high the rear axle is above the road in nuPlan, Argoverse 2 and PandaSet. `streetloom.rigs.APPROXIMATE` lists what had to be estimated.

## How they are checked

- **In rendered pictures.** The depth of every camera is put back into the world with the published calibration and compared with what other cameras see there. Nearly all sit within 2 cm and 0.1 degrees of their place. `tests/test_rigs.py` does this for five rigs: a camera turned by half a degree or moved by 10 cm fails.
- **Against real pictures.** LiDAR points of real drives, projected with `streetloom.project`, were laid over the real pictures of nuScenes, Argoverse 2, PandaSet and nuPlan. This also tells whether a dataset publishes its pictures with the distortion of the lens: nuPlan does, PandaSet does not, although its calibration lists one.

## Differences from the originals

- Every sensor measures at every step. `streetloom.rigs.RATES` has the real rates, for those who want to leave some out.
- A picture is taken at one instant. In a real 120 degree camera that reads its rows in 30 ms, something 10 m to the side leans by about 14 pixels at 5 m/s and 42 at 15 m/s. Give a camera [`readout`](cameras#effects-of-the-lens) for one that is read row by row.
- Of the lens distortion the radial part is kept. What is left out moves the corners of nuPlan by up to 4 pixels and those of Waymo by up to 7, and most of the picture by less than 1.
- A radar gives as many points as the real one can report at most.
- LiDARs on the roof see the simulator's own car, which has another shape than the original. Cameras do not see it.

A rig of your own gets a name with [`plugins.register`](plugins#a-rig-or-a-map).

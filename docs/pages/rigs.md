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
| `nuplan` | 8 of 1920 x 1080 | 5 | | 960 MiB |
| `argoverse2` | 9 of 2048 x 1550 | 2 | | 1162 MiB |
| `waymo` | 5 of 1920 x 1280 or 886 | 5 | | 840 MiB |
| `ncore` | 7 of 1920 x 1080 | 1 | 5 | 953 MiB |
| `nuscenes` | 6 of 1600 x 900 | 1 | 5 | 773 MiB |
| `kitti360` | 2 of 1408 x 376, 2 fisheyes of 1400 x 1400 | 2 | | 706 MiB |
| `pandaset` | 6 of 1920 x 1080 | 2 | | 981 MiB |
| `pccr_r1`, `pccr_r9` (truck) | 8 and 7 of 1280 x 720 | 1 | | 727 and 717 MiB |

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

From one published calibration of each dataset. Cars of the same fleet differ by centimetres and tenths of a degree. `streetloom.rigs.APPROXIMATE` lists what had to be estimated, such as the places of the LiDARs of nuPlan.

## Differences from the originals

- Every sensor measures at every step. `streetloom.rigs.RATES` has the real rates, for those who want to leave some out.
- A picture is taken at one instant. Give a camera [`readout`](cameras#effects-of-the-lens) for one that is read row by row.
- Of the lens distortion the radial part is kept.
- A radar gives as many points as the real one can report at most.
- LiDARs on the roof see the simulator's own car, which has another shape than the original. Cameras do not see it.

A rig of your own gets a name with [`plugins.register`](plugins#a-rig-or-a-map).

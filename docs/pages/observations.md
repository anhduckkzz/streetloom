title: Observations
description: Names, shapes, types and units of everything that reset and step return.

In the shapes, W is the number of worlds, C of cameras. Everything is a numpy array with `device="cpu"` and a tensor with `device="cuda"`.

## Pictures

| Name | Shape | Type | Contents |
|---|---|---|---|
| `rgb` | W, C, height, width, 3 | uint8 | colour |
| `depth` | W, C, height, width | float32 | metres along the axis of the camera; with a wide lens, the distance from it. 0 is sky |
| `semantic` | W, C, height, width | uint8 | [class](#classes) |
| `instance` | W, C, height, width | int32 | number of the object, 0 is sky |
| `normal` | W, C, height, width, 3 | int8 | direction of the surface: right, down, away from the camera; 127 is 1 |
| `flow` | W, C, height, width, 2 | float32 | pixels moved right and down since the last step |
| `events` | W, C, height, width | int8 | brightness events since the last picture, above 0 is brighter |
| `event_times` | W, C, height, width, 2 | uint8 | first and last of them, 1 to 255 over the step |
| `boxes` | W, C, `max_boxes`, 20 | float32 | what the camera sees, nearest first, see [boxes](#boxes) |
| `neural` | as `rgb` | uint8 | repainted by a [network](neural-rendering) |

With cameras of different sizes each of these is a list with one array `(W, height, width, ...)` for each camera.

## Range sensors and voxels

| Name | Shape | Contents |
|---|---|---|
| `lidar` | W, rays, 4 | forward, left, up in metres from the sensor, as it looks, intensity; intensity 0 is no return |
| `lidar_tag` | W, rays, 2 | class, instance |
| `radar` | W, points, 4 | velocity away from the radar in m/s, azimuth to the left and altitude in radians, distance; 0 is no return |
| `radar_tag` | W, points, 2 | class, instance |
| `voxel` | W, x, y, z | class of each cube, 0 is nothing |
| `voxel_instance` | W, x, y, z | number of the object |

Several LiDARs or radars give lists.

## Vectors

`ego` is `(W, 15)`, with the columns of `streetloom.EGO`:

| Column | Name | Unit |
|---|---|---|
| 0, 1 | `x`, `y` | metres on the map; on `city`, which repeats, they start again at its edge, see [maps](maps#coordinates) |
| 2 | `yaw` | radians |
| 3, 4 | `speed`, `acceleration` | m/s, m/s² |
| 5 | `steer` | share of full steering |
| 6 | `lateral` | metres left of the middle of the lane |
| 7 | `heading_error` | radians against the lane |
| 8 | `speed_limit` | m/s |
| 9, 10 | `light`, `stop_distance` | 0 none, 1 green, 2 yellow, 3 red; metres to the stop line |
| 11 | `progress` | metres along the route in this step |
| 12, 13 | `yaw_rate`, `side_speed` | rad/s, m/s |
| 14 | `grip` | 1 is dry asphalt |

`route` is `(W, 20, 2)`: the next points of the route, forward and left of the car.

`objects` is `(W, 32, 8)`: the nearest vehicles and people, nearest first, in the frame of the car: `kind` (1 vehicle, 2 person), `x`, `y`, `yaw`, `speed`, `length`, `width`, `valid`.

## Boxes

The columns of `streetloom.BOX`: `id`, `class`, the box round the visible pixels (`x0`, `y0`, `x1`, `y1`), the number of `pixels`, the box round the whole object (`full_x0` to `full_y1`), then in the frame of the car `x`, `y`, `z` of the centre, `length`, `width`, `height`, `yaw`, `speed` and `distance`. Unused rows are 0.

## Classes

| Number | Class | Number | Class | Number | Class |
|---|---|---|---|---|---|
| 1 | road | 8 | sign | 16 | bus |
| 2 | pavement | 9 | vegetation | 18 | motorcycle |
| 3 | building | 10 | terrain | 19 | bicycle |
| 4 | wall | 11 | sky | 20 | street furniture |
| 5 | fence, railing | 12 | person | 21 | boat |
| 6 | pole | 13 | rider | 23 | water |
| 7 | traffic light | 14 | car | 24 | road line |
| 28 | crash barrier | 15 | truck | 26 | bridge |

## Flags

`info["flags"]` is a sum for each world:

| Name | Value | Ends the episode |
|---|---|---|
| `HIT_VEHICLE` | 1 | yes |
| `HIT_PERSON` | 2 | yes |
| `HIT_STATIC` | 4 | yes |
| `OFF_ROAD` | 8 | yes |
| `RED_LIGHT` | 16 | no |
| `OFF_ROUTE` | 32 | yes |
| `TRIP_END` | 64 | as `truncated`: the road ends here |

```python
import streetloom

with streetloom.make(cameras=None, device="cpu") as env:
    env.reset(seed=0)
    *_, info = env.step()
    crashed_into_car = info["flags"] & streetloom.HIT_VEHICLE != 0
```

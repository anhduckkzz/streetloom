# LiDAR and radar

> Exact rays for clean labels, or a real sensor with its rings, echoes, ghosts and losses, in the beam layouts of known models.

## LiDAR

```python
import streetloom

env = streetloom.make(cameras=None, lidar="hdl32", device="cpu")
obs = env.reset(seed=0)
points = obs["lidar"][0]                # (rays, 4): x forward, y left, z up as the sensor looks, intensity
tags = obs["lidar_tag"][0]              # (rays, 2): class, instance
hits = points[points[:, 3] > 0]         # intensity 0: no return
env.close()
```

![The live scan of a LiDAR with 64 beams: rings on the road around the car, the blind circle close to it, and shadows behind what stands in the way.](lidar-rings.webp)

`lidar=True` is an exact sensor with 64 beams of 1024 points. Names give the layouts of known sensors, with everything realistic switched on:

Name Layout vlp16 16 beams x 1800, 360° round, 100 m hdl32 32 beams x 2170, 360° round, 100 m hdl64 64 beams x 2048, 360° round, 120 m os1_128 128 beams x 1024, 360° round, 120 m at128 128 beams x 1200, 120° round, 210 m

A dict changes or replaces a layout, and a list gives several sensors:

```python
env = streetloom.make(cameras=None, device="cpu", lidar=[
    dict(name="os1_128", z=2.0),
    dict(beams=16, steps=512, lower=-15, upper=15, fov=120, x=2.3, z=0.6, label="bumper"),
])
obs = env.reset(seed=0)
[scan.shape for scan in obs["lidar"]]   # a list, one entry for each sensor
points, tags = streetloom.cloud(obs, env.lidars)   # all of them in one cloud, without rays that hit nothing
env.close()
```

Each scan counts from its own sensor and in its axes: x is where the sensor looks, so a LiDAR with `yaw=90` has its x to the left of the car. `streetloom.cloud` turns every scan to the car and adds where the sensor sits, so its heights count from the road. Do the same before you give several scans to one network.

| Setting | Meaning |
|---|---|
| `beams`, `steps` | beams above each other, and points of one turn |
| `lower`, `upper` or `angles` | elevation of the beams in degrees, evenly spread or one by one |
| `fov`, `start`, `range` | how far round, where it starts (degrees to the left), how far it reaches. Without `start` the middle column looks ahead and the seam lies behind. A `fov` below 0 turns to the left |
| `aside` | degrees each beam points to the side of the others, as in most spinning sensors; the known layouts have theirs |
| `x`, `y`, `z`, `yaw`, `pitch`, `roll`, `label` | place and name |

### Realism

A real LiDAR does not measure along lines. It sends a pulse that widens on its way, listens for what comes back, and decides. The simulator does the same: six rays for each pulse, their echoes in order of time, and a threshold.

Each of these can be set alone. `real=True` turns on all of them except `returns`.

| Setting | Meaning |
|---|---|
| `noise` | error of the distance in metres |
| `drop` | share of points lost at random |
| `divergence` | width of the beam in thousandths, sideways and upwards. Pulses that meet an edge give two echoes; if those lie close together, one point between the two |
| `returns` | 2 for the strongest and the last echo. The second ones follow as a block of the same size |
| `multipath` | wet roads and glass throw part of the light on, so things appear mirrored below the road or behind a window |
| `own_car` | the car the sensor stands on is seen too. By itself on for sensors outside its body, such as on the roof |
| `near` | metres within which it sees nothing |
| `stray` | share of points made by daylight alone |
| `resolution`, `jitter` | steps of the distance in metres; unsteadiness of the motor, as a share of one step |
| `material`, `reach` | intensity and losses depend on surface and angle; `reach` is where a surface that reflects 10 % still returns every other pulse |
| `air` | rain and fog weaken returns and make false ones |
| `sweep` | one turn takes the whole step, so moving things are distorted: each point counts from where the sensor was when it was measured, as in raw recordings. At 10 m/s what stands ahead is some 0.3 m off the exact boxes, which are those of the end of the turn |

### Which point is which

```python
env = streetloom.make(cameras=None, lidar=dict(name="hdl32", returns=2), device="cpu")
obs = env.reset(seed=0)
plan = streetloom.layout(env.lidars[0], env.dt)      # ring, column, echo, time, azimuth, elevation of every point
ring_5 = obs["lidar"][0][(plan["ring"] == 5) & (plan["echo"] == 0)]
env.close()
```

`time` is when in the turn the point was measured, which is what programs that undo the motion of the car want.

## Radar

```python
env = streetloom.make(cameras=None, radar=["front", dict(name="corner", yaw=135, x=-2, y=0.8)], device="cpu")
obs = env.reset(seed=0)
obs["radar"][0].shape                   # (worlds, points, 4): velocity, azimuth, altitude, distance
env.close()
```

Velocity is positive for what moves away. `radar_tag` has class and instance. `cone=[(10, 150), (45, 70)]` describes a radar that sees less far to the sides: pairs of an angle and a distance.

With `real=True`, which the known layouts have, the radar has the faults that trackers must live with:

| Setting | Meaning |
|---|---|
| `multipath` | echoes by way of a metal side or a wall: ghosts behind it, with a speed of their own |
| `doppler` | wheels and legs move at another speed than the body they belong to |
| `stray` | share of points out of nothing |
| `resolution` | steps of the distance in metres. Angles get less certain to the sides |
| `near` | metres within which it sees nothing |

The widths, losses and offsets follow data sheets and the calibration files of the makers where those are public, and are typical values elsewhere. No single device was measured.

## On the GPU

LiDAR uses ray tracing where the card has it, and shares the scene with the cameras. With `device="cuda"` the points are PyTorch tensors.

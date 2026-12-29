# LiDAR and radar

> Exact rays for clean labels, or the noise, rain and motion of a real sensor, with the beam layouts of known models.

## LiDAR

```python
import streetloom

env = streetloom.make(cameras=None, lidar="hdl32", device="cpu")
obs = env.reset(seed=0)
points = obs["lidar"][0]                # (rays, 4): x forward, y left, z up, intensity
tags = obs["lidar_tag"][0]              # (rays, 2): class, instance
hits = points[points[:, 3] > 0]         # intensity 0: no return
env.close()
```

![One scan of a LiDAR, coloured by class and seen from behind the car.](lidar.webp)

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
env.close()
```

| Setting | Meaning |
|---|---|
| `beams`, `steps` | beams above each other, and points of one turn |
| `lower`, `upper` or `angles` | elevation of the beams in degrees, evenly spread or one by one |
| `fov`, `start`, `range` | how far round, where it starts, how far it reaches |
| `x`, `y`, `z`, `yaw`, `pitch`, `roll`, `label` | place and name |

### Realism

Each of these can be set alone. `real=True` turns on all of them.

| Setting | Meaning |
|---|---|
| `noise` | error of the distance in metres |
| `drop` | share of points lost at random |
| `material`, `reach` | intensity and losses depend on surface and angle; `reach` is where a surface that reflects 10 % still returns every other pulse |
| `air` | rain and fog weaken returns and make false ones |
| `sweep` | one turn takes the whole step, so moving things are distorted |

## Radar

```python
env = streetloom.make(cameras=None, radar=["front", dict(name="corner", yaw=135, x=-2, y=0.8)], device="cpu")
obs = env.reset(seed=0)
obs["radar"][0].shape                   # (worlds, points, 4): velocity, azimuth, altitude, distance
env.close()
```

Velocity is positive for what moves away. `radar_tag` has class and instance. `cone=[(10, 150), (45, 70)]` describes a radar that sees less far to the sides: pairs of an angle and a distance.

Rays travel straight. Echoes over several surfaces, which make ghosts in real radars, are not simulated.

## On the GPU

LiDAR uses ray tracing where the card has it, and shares the scene with the cameras. With `device="cuda"` the points are PyTorch tensors.

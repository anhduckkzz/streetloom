title: Motion and position
description: Inertial unit, satellite receiver and wheel speeds, with the errors of real ones, for localisation and sensor fusion.

Cameras and rays tell what is around the car. These three tell what the car itself does, and each of them is wrong in its own way.

```python
import streetloom

env = streetloom.make(cameras=None, device="cpu", sensors=["inertial", "gnss", "wheels"])
obs = env.reset(seed=0)
for _ in range(40): obs, *_ = env.step()
print(obs["inertial"].shape, obs["gnss"].shape, obs["wheels"].shape)
env.close()
```

| Name | One row for each world |
|---|---|
| `inertial` | force per kilogram ahead, left and up in m/s², at rest 9.81 upwards; turning about these axes in rad/s |
| `gnss` | x, y, z in the coordinates of `env.world(w).ego`; speed along x and y; the accuracy it believes in; the age of the reading in seconds |
| `wheels` | speed of each wheel in m/s: front left, front right, rear left, rear right; the steering angle in radians |

## What is wrong with them

- **Inertial unit**: noise, an offset that differs each time it is switched on, and a slow drift of that offset. Integrate it and you leave the road within a minute.
- **Satellite receiver**: an error of about a metre that wanders slowly, so averaging does not help. Ten readings a second. In tunnels and under bridges there is none: the last one stays, and its age grows.
- **Wheels**: counted by marks, with a radius that is never quite right. A wheel that locks or spins says so, and is then no measure of how fast the car is.

The errors depend only on the seed, the episode and the step, so a repeated drive gives the same readings.

## A device of your own

```python
from streetloom.sensors import Gnss, Inertial

env = streetloom.make(cameras=None, device="cpu", sensors={
    "rtk": Gnss(error=.015, drift=20, noise=.005, rate=20),       # corrected by a base station
    "cheap": Gnss(error=3., drift=90),
    "tactical": Inertial(noise=(3e-4, 5e-6), bias=(.005, 5e-5), drift=(1e-4, 1e-6)),
})
env.reset(seed=0); env.close()
```

The defaults are typical of automotive parts, not measured on one device. Houses beside the road do not disturb the satellites yet. `"imu"` remains the exact one, with three numbers and no errors.

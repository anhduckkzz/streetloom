title: Voxels and occupancy
description: What fills the space round the car, as a grid of cubes with classes and instances.

```python
import streetloom
from streetloom import voxel

env = streetloom.make(voxels=True, cameras="surround", width=320, height=180, device="cpu")
obs = env.reset(seed=0)
obs["voxel"].shape                      # (1, 200, 200, 16): class of each cube, 0 = nothing
obs["voxel_instance"].shape             # which object it is
```

`voxels=True` is the grid of Occ3D-nuScenes: 40 metres each way, from 1 metre below the road to 5.4 above it, in cubes of 40 cm. The first index goes forward, the second to the left, the third up.

![A street as cubes of 25 cm, coloured by class.](voxels.webp)

## Another grid

```python
other = streetloom.make(cameras=None, voxels=dict(x=(0, 50), y=(-20, 20), z=(-1, 4), size=.25), device="cpu")
other.reset(seed=0)["voxel"].shape      # (1, 200, 160, 20)
other.close()
```

## Helpers

```python
labels = voxel.occ3d(obs["voxel"])      # labels of Occ3D-nuScenes, 17 = free
middles = voxel.centers(env)            # (200, 200, 16, 3): where each cube is
known = voxel.seen(env, obs)            # which cubes a camera sees; nobody can know the others from pictures
env.close()
```

`seen` needs the `depth` output. Use it as a mask in training, as the benchmarks do.

## Good to know

- A cube counts as filled when a surface runs through it. Closed things, such as houses, are hollow.
- The own car is left out, as in the datasets. `voxels=dict(own_car=True)` puts it in, for pictures from behind the car.
- Voxels need a GPU with ray tracing. They take about 2 ms and hardly any memory on top of the default light on an RTX 4060 Laptop; with `quality="light"` they need about 120 MiB of their own.
- In the [live window](live-window), key 7 shows them.

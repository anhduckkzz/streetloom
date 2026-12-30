title: Performance and memory
description: What costs time and memory, and how to get more of both.

[Colab, Kaggle and servers](platforms#measured-speeds) has measured speeds for three graphics cards.

## Look first

```python
import streetloom

env = streetloom.make(cameras="surround", width=640, height=360, device="cpu")
env.reset(seed=0); env.step()
stats = env.stats()              # gpu_ms, the milliseconds of each pass, and vram_mib
env.close()
```

## Faster

| Change | Effect |
|---|---|
| `device="cuda"` | no copy to the processor: about 4 ms for six pictures of 1280 x 720 |
| fewer `outputs` | saves memory at once; without `rgb` and `events` most of the drawing time too |
| `step(images=False)` | no drawing in this step |
| more `worlds`, smaller pictures | one simulator with many worlds shares everything |
| `quality="light"` | about a third less time than `fast`, with flatter light. See [How light is worked out](weather#how-light-is-worked-out) |
| `shadows=False` | good for pictures of 128 x 72 and less |
| `indirect_light=False`, `ambient_occlusion=False` | flatter light |
| `antialias=False` | jagged edges |
| `lod_pixels=1.5` | coarser meshes in the distance |

## Smaller

Only the parts of textures that a camera sees are loaded, and unloaded again. That is why the size of the city hardly matters. What does take memory is pictures: their number, size and outputs.

`vram_budget=900` sets a limit in MiB for everything the simulator uses. If the settings do not fit, `make` says so at once.

## Many worlds

All worlds share the map, meshes and textures. The second world of the same picture size costs only its pictures and shadows. Traffic is computed on the processor, one thread for each core, so on machines with few cores the number of `vehicles` and `pedestrians` matters more than the pictures.

## Measure it yourself

```python
import time

env = streetloom.make(worlds=16, cameras="front", width=320, height=180, device="cpu")
env.reset(seed=0)
for _ in range(20): env.step()                # textures arrive in the first steps
t = time.perf_counter()
for _ in range(50): env.step()
print((time.perf_counter() - t) / 50 * 1000, "ms", env.stats()["vram_mib"], "MiB")
env.close()
```

Laptops lower their clocks when warm or on battery. Compare only numbers from the same minute.

title: Recording and replay
description: Keep a drive in a small file and look at it again with other sensors.

```python
import os, streetloom, tempfile

path = os.path.join(tempfile.mkdtemp(), "drive.lsr")
env = streetloom.make(map="hills", cameras=None, device="cpu")
env.record(path)                                             # all worlds start again
for _ in range(50): env.step()
env.stop_recording(); env.close()

for obs in streetloom.Replay(path, cameras="surround", width=320, height=180, weather="rain", device="cpu"):
    pass                                                     # the same drive, seen by six cameras in the rain
```

A recording holds what the drive was made of: settings, seeds, actions and orders. That takes about 0.6 MB for an hour of one world. Playing it back drives it again, with the sensors you ask for then.

## What it is good for

- Drive quickly without pictures, then render only the drives that turned out interesting.
- Render the same drive in ten kinds of weather, or with the [sensors](rigs) of another car.
- Send somebody a problem that they can watch.

## Across versions

Driving again gives the same result only with the same version of Streetloom. A check every 50 steps tells you if it does not. To play a recording with later versions, store where everybody was as well:

```python
env = streetloom.make(cameras=None, device="cpu")
env.record(path, poses=True)
for _ in range(20): env.step()
env.close()
for obs in streetloom.Replay(path, poses=True, cameras="front", width=320, height=180, device="cpu"): pass
```

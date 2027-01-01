title: Cameras
description: Place, lens, sensor, exposure and size, for each camera on its own, or a whole camera by name.

## Ready-made sets

`cameras="front"` is one camera behind the windscreen. `cameras="surround"` is six that see all the way round. `cameras=None` makes no pictures. [Sensor rigs](rigs) have the cameras of known datasets.

## From outside

The car that is driven is left out of the pictures, because cameras usually sit on it. `own_car=True` shows it, for a camera that follows:

```python
import streetloom

behind = streetloom.make(cameras=[dict(x=-7.6, z=2.9, pitch=-7, fov=68)], own_car=True, device="cpu")
behind.reset(seed=0)["rgb"].shape       # (1, 1, 720, 1280, 3)
```

`fly_to` takes the first camera of the first world off the car and puts it anywhere. `look` takes the picture again without moving time, so you can stop at an instant and walk around it:

```python
import math

car = behind.world(0).ego
for turn in range(0, 360, 60):
    a = math.radians(turn)
    behind.fly_to((car.x + 9 * math.cos(a), car.y + 9 * math.sin(a), car.z + 3), at=(car.x, car.y, car.z + 1))
    picture = behind.look()["rgb"][0, 0]

behind.fly_to((car.x, car.y, 120), pitch=-90)      # or straight down from 120 m
behind.step()
behind.fly_to()                                    # back on the car, and env.show_own_car() shows or hides the car itself
behind.close()
```

The camera stays where you put it while the traffic drives on. Pictures and their labels are right from anywhere. What is given in the car's frame, such as `objects` and `boxes`, still is. Recordings for [replay](recording) do not keep these moves.

## Your own

Give a list with one dict for each camera. What you leave out has a default.

```python
import streetloom

env = streetloom.make(device="cpu", width=640, height=360, cameras=[
    dict(label="front", x=1.6, z=1.5, fov=60),
    dict(label="left", x=1.0, y=0.8, yaw=70, fov=100),
    dict(label="fisheye", x=2.2, z=0.9, lens="equidistant", fov=190, width=480, height=480),
])
obs = env.reset(seed=0)
[c["label"] for c in env.camera_list]
[picture.shape for picture in obs["rgb"]]       # different sizes: a list, one array for each camera
env.close()
```

| Setting | Default | Meaning |
|---|---|---|
| `x`, `y`, `z` | 0, 0, 1.75 | metres forward and left of the middle of the car, and above the road |
| `yaw`, `pitch`, `roll` | 0 | degrees; yaw to the left |
| `fov` | 70 | horizontal field of view in degrees; 190 for fisheye lenses |
| `width`, `height` | those of the environment | pixels |
| `label` | none | a name of your own |

If all cameras have the same size, a picture output is one array `(worlds, cameras, height, width, ...)`. Otherwise it is a list with one entry for each camera.

## Outputs

`outputs` says which pictures are made: `rgb`, `depth`, `semantic`, `instance`, `normal`, `flow`, `events` and `boxes`. The first four are on by default. They all come from the same geometry, so they fit to the pixel. [Observations](observations) has their types and units.

![Classes, as in obs["semantic"].](semantic.webp)

![Depth: near is bright.](depth.webp)

![Optical flow: the colour shows the direction, the strength how fast.](flow.webp)

## Lenses

| `lens` | Parameters |
|---|---|
| `pinhole` | `fov`, or `focal` and `center` in pixels |
| `radial` | `focal`, `center`, `k` = k1, k2, k3 |
| `kannala_brandt` | `focal`, `center`, `k` = k1 to k4, as in OpenCV's fisheye model |
| `ftheta` | `center`, `k`: the angle as a polynomial of the distance from the centre in pixels |
| `equidistant`, `equisolid`, `stereographic` | `fov` or `focal` |

![An equidistant fisheye of 200 degrees.](fisheye.webp)

With a wide lens, `depth` is the distance from the camera and not along its axis. Fisheye pictures are put together from several ordinary projections and resampled, so they are a little softer.

`streetloom.project(camera, points)` tells where points of the car's frame appear in a picture, for every lens:

```python
env = streetloom.make(cameras=[dict(lens="kannala_brandt", focal=300, k=(-.02, .003), width=640, height=480)], device="cpu")
pixels, visible = streetloom.project(env.camera_list[0], [[20.0, 1.0, 0.5]])
env.close()
```

## A whole camera by name

A perfect picture is the first thing that tells a network it is looking at a simulator. `look` sets everything between the light and the file at once: the softness of the lens, the noise of the sensor, exposure, colours, sharpening and compression.

```python
env = streetloom.make(look="machine", cameras=[dict(), dict(look="dashcam", jpeg=40)], width=640, height=360, device="cpu")
env.reset(seed=0); env.close()
```

| Look | The kind of camera |
|---|---|
| `machine` | industrial camera behind the windscreen: plain colours, fine noise, star and glow around lamps |
| `hdr` | front camera of a driver assistant: several exposures in one, soft, cool |
| `ccd` | older machine camera with little range: white skies, hard shadows |
| `log` | sixteen bits squeezed into eight: flat, little colour |
| `phone` | smooth, cool and strongly compressed |
| `action` | vivid and sharpened, with fringes in the corners |
| `dashcam` | cheap lens, much noise, sharpening and compression |
| `cinema` | film colours, motion blur, darker corners |

`look` beside `cameras` is for all cameras that name none themselves. Any other setting of a camera wins over its look, and `streetloom.LOOKS` shows what each one contains. They are set by eye after typical cameras of their kind, not measured on one device.

## Exposure and colour

| Setting | Default | Meaning |
|---|---|---|
| `exposure` | `"fixed"` | `"auto"` measures each picture, as a real camera does |
| `ev` | 0 | brighter or darker, in stops |
| `tone` | `"film"` | also `standard`, `vivid`, `flat`, `clipped`, `log`, `raw` |
| `contrast`, `saturation` | from `tone` | 1 is neutral |
| `white` | (1, 1, 1) | gain of red, green and blue |
| `vignette` | 0 | darker corners |
| `noise` | off | `True`, or two shares: from light and from the sensor; it grows with the exposure |
| `bayer` | off | a sensor that sees one colour per pixel and works out the other two: fine patterns get false colours, noise becomes coarser |
| `sharpen` | 0 | by the camera's own processor; 1 is strong |
| `jpeg` | 0 | quality of the saved picture from 1 to 100, with half the colour detail; 0 leaves it out |

## Effects of the lens

These change colours only. Labels, depth and boxes stay as they are: with `readout`, those of the moment at which the middle row is read.

| Setting | What it does |
|---|---|
| `shutter` | seconds the shutter is open: motion blur that follows each pixel, up to 32 pixels to either side |
| `readout` | seconds from the first row of the picture to the last. In a rolling shutter what stands leans when the camera passes it, and what moves gets longer or shorter; phones take about .01, cheap cameras .02 to .03 |
| `flare` | glare, star and reflections when the sun shines into the lens; 1 as in a common lens |
| `drops` | raindrops on the glass while it rains; they sit, dry up or run down |
| `soft` | how far a point spreads, in pixels: .5 is a good lens, 1 a cheap one |
| `fringe` | pixels that red and blue lie apart in the corners |
| `glare` | the glow around lamps at night; 1 as in a common lens, 0 for none |

```python
env = streetloom.make(cameras=[dict(shutter=.02, flare=1, drops=1, exposure="auto", noise=True)], weather="rain", width=640, height=360, device="cpu")
env.reset(seed=0); env.close()
```

For six cameras of 1280 x 720 on an RTX 4060 Laptop, blur takes about 3.5 ms, flare and drops under 1 ms each.

## Event cameras

With `"events"` in `outputs` you get the brightness events since the last picture, and `event_times`. `event_threshold` sets the change of log brightness that triggers one, `event_spread` how much it differs between pixels. `streetloom.event_list` turns the pictures into a list of events. They are computed once per step, not for each microsecond.

## Bounding boxes

`"boxes"` in `outputs` gives, for each camera, up to `max_boxes` objects, nearest first: the box round the visible pixels, the box round the whole object, and its 3D box in the car's frame. The columns are listed in `streetloom.BOX`; `streetloom.corners` gives the eight corners.

![Boxes round what the camera sees, with the distance of each.](boxes.webp)

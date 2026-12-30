title: Weather and light
description: Ten presets, a free mix, and what each does to pictures and tyres.

`weather` takes a name, a list with one name for each world, or `"random"`, which draws again at every start.

```python
import streetloom
streetloom.WEATHER          # clear, morning, cloudy, sunset, mist, night, rain, night_rain, after_rain, storm
```

![clear](w_clear.webp)

![sunset](w_sunset.webp)

![mist](w_mist.webp)

![rain](w_rain.webp)

![night_rain](w_night_rain.webp)

## A mix of your own

```python
env = streetloom.make(worlds=2, cameras="front", width=320, height=180, device="cpu")
env.reset(seed=0)
env.set_weather("cloudy", wet=1, rain=0.4, fog=0.01)       # all worlds
env.set_weather("morning", world=1)                        # only the second one
env.step(); env.close()
```

| Value | Range | Meaning |
|---|---|---|
| `sky` | clear, morning, cloudy, sunset, mist, night | light and clouds |
| `wet` | 0 to 1 | puddles, reflections, and less grip |
| `rain` | 0 to 1 | falling rain |
| `fog` | density per metre | 0.02 is thick |
| `night` | 0 to 1 | street lamps, headlamps and lit windows |

It lasts until the next reset.

## How light is worked out

`quality` chooses between speed and truth. Labels are the same in all three.

| Quality | What it does |
|---|---|
| `"light"` | sky light is estimated from what the picture shows; the fastest |
| `"fast"` | the default: rays to the surroundings find corners, contact shadows and the soft edge of the sun's shadow |
| `"photo"` | light is followed over several surfaces, `passes` times for each pixel, then smoothed; seconds for each picture |

```python
env = streetloom.make(cameras="front", quality="photo", passes=16, weather="sunset", width=320, height=180, device="cpu")
env.reset(seed=0); env.close()
```

`fast` and `photo` need a GPU with ray tracing. Use `photo` for stills and test sets, and `fast` for everything that has to keep moving. Pictures of the same start are the same byte for byte in each quality.

## What else changes

- Wet roads have less [grip](driving#tyres), and in heavy rain fast tyres swim.
- Wet roads mirror the light of a [LiDAR](lidar-radar#realism): fewer points on the road, and ghosts below it.
- On wet roads wheels throw up spray, more with speed and in puddles. It hides what is behind a car from cameras, and a realistic LiDAR gets echoes from it.
- Rain and fog weaken a realistic [LiDAR](lidar-radar#realism) and give false returns.
- `drops` on a [camera](cameras#effects-of-the-lens) collects rain on the lens.

Street lamps and headlamps light the road. In `fast` and `photo` the two strongest at each point also cast shadows.

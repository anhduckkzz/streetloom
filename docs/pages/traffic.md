title: Traffic and people
description: What the others do on their own, and how to change it.

`vehicles` and `pedestrians` set how many there are in each world, 60 of each by default. Traffic stays near your car: what falls more than about 300 m behind is moved closer.

## Vehicles

Cars, taxis, vans, buses, trucks, motorbikes and cyclists follow their lanes, keep a gap to the one ahead, stop at red lights and signs, give way, change lanes, merge, and swing out before a tight turn if they are long. They indicate and brake with the right lamps.

In streets, about one light vehicle in fourteen is a bicycle. `cyclists` sets that share, from 0 to 1. Cyclists keep to the side of the lane, ride at up to about 20 km/h and stay off fast roads.

About one light vehicle in seventeen is a motorbike or a scooter. `motorbikes` sets that share. They ride as fast as the cars, and only motorbikes use fast roads. Their riders wear helmets.

There are 60 kinds of cars, vans, buses and trucks, each with a shape, size, weight and cabin of its own. Give the name as `kind`, for example `world.car(ahead=20, kind="ambulance")`:

| Group | Names |
|---|---|
| Saloons and coupes | `sedan`, `saloon`, `executive`, `commuter`, `notchback`, `esedan`, `fastback`, `liftback`, `classic`, `coupe` |
| Small cars | `hatch`, `hothatch`, `compact`, `supermini`, `mini`, `retro`, `micro`, `cityev`, `kei`, `tallwagon` |
| Estates | `wagon`, `estate`, `allroad` |
| Off-roaders and crossovers | `suv`, `smallsuv`, `bigsuv`, `longsuv`, `coupesuv`, `esuv`, `crossover`, `softroader`, `offroad`, `trail`, `boxy` |
| People carriers | `mpv`, `familyvan`, `minibus`, `shuttle` |
| Pick-ups | `pickup`, `singlecab`, `longbed` |
| Vans | `van`, `panel`, `highroof`, `parcel` |
| Trucks | `truck`, `box`, `flatbed`, `tipper`, `garbage`, `tanker`, `minitruck` |
| Buses | `bus`, `coach`, `school` |
| Taxis and services | `taxi`, `cab`, `police`, `ambulance`, `fire` |
| Two wheels, with a rider | `motorbike`, `motorbike_woman`, `scooter`, `scooter_woman`, `cyclist`, `cyclist_woman`, `cyclist_child` |

In labels, pick-ups, `minitruck` and `parcel` are trucks and `shuttle` is a bus, as in nuScenes; the other vans and people carriers are cars. [Motion data](motion) calls `van`, `panel`, `minibus`, `highroof` and `ambulance` vans.

The same names, and those of plugins, are listed under `vehicles` in `streetloom.plugins.catalog()`. Police cars, ambulances, fire engines and some large trucks are rare in traffic.

## People

People walk on pavements and cross where and when the lights allow it. Those who are hit fall and stay down. Bicycles, motorbikes and scooters tip over and throw their rider off.

## Change how one drives

```python
import streetloom

env = streetloom.make(cameras=None, vehicles=30, pedestrians=20, device="cpu")
env.reset(seed=0)
world = env.world(0)

car = world.car(ahead=20, lane=0, speed=8)
car.tune(max_speed=6, gap=2.5, ignore_lights=0.3)     # slow, careful, and runs three of ten red lights
car.change_lane(1)                                    # to the left as soon as there is room
for _ in range(40): env.step()
print(car.ahead, car.left, car.speed)

bold = sorted(world.cars(), key=lambda c: c.distance)[:5]
for c in bold: c.tune(gap=0.6, briskness=1.3)         # the five nearest are in a hurry
env.close()
```

| `tune` | Meaning |
|---|---|
| `max_speed`, `briskness` | m/s, and the share of the speed limit it drives |
| `braking` | how hard it slows to `max_speed`, in m/s² |
| `gap`, `room` | seconds to the car ahead, and metres kept when standing |
| `offset` | metres left of the middle of the lane |
| `ignore_lights`, `ignore_signs`, `ignore_cars`, `ignore_people` | chance from 0 to 1, drawn again in every lane |
| `change_lanes` | whether it changes lanes on its own |

## Traffic lights

Lights follow a clock. A world can also be told what they show, and everybody obeys: drivers, people on crossings, pictures, labels and observations.

```python
env = streetloom.make(cameras=None, vehicles=30, pedestrians=20, device="cpu")
env.reset(seed=0)
world = env.world(0)
light = world.light_ahead()                  # the next one for the car, or None
if light is not None:
    world.set_light(light, "red")            # and all that turn together with it
    print(world.light(light))
    world.set_light(light, "green")          # the crossing roads turn red
    world.set_light(light, None)             # by the clock again
env.close()
```

It lasts until the world starts again. `env.map.lights` lists all of them with their places.

## Collisions

Vehicles push each other by their mass, and slide and spin until friction stops them. Cars roll over where their wheels dig in, at a kerb or in soil, and tall ones on asphalt too.

Bodies give way where they are hit, deeper in a harder crash. Pictures, masks, depth, LiDAR and the next collision all use the dented shape; 3D boxes keep the size of the undamaged car. Paint is scraped, lamps and panes break, and pieces of glass and plastic come to rest on the road. `reset` makes every car whole again.

## What is simplified

People do not avoid each other. Traffic keeps to its lanes until it is hit; only your own car has tyres, springs and an engine that are worked out. On real maps with very dense junctions, cars still brush each other now and then. [Limits](limits) has the rest.

title: Maps
description: Three maps come along. Any OpenDRIVE or OpenStreetMap file can be driven too.

| `map=` | What it is |
|---|---|
| `"city"` | the default: a dense grid of 8 x 8 blocks of 128 m that repeats, so there is no edge. `tiles` changes its size |
| `"region"` | 27.8 km of varied roads: city with one-way streets and a six-way junction, streets and a viaduct on three levels, a motorway with ramps and a flyover, a river with a bridge, a tunnel and a ferry, a roundabout, suburbs, farmland, forest and dirt tracks |
| `"hills"` | a small town with bends and slopes of up to 7.5 % |
| a path | an `.xodr` or `.osm` file |

`map_seed` builds other houses, trees and street furniture along the same roads.

## OpenStreetMap

Choose an area on [openstreetmap.org](https://www.openstreetmap.org/export), press Export, and drive on the file:

```python notest
env = streetloom.make(map="district.osm")
```

It is converted each time. For large areas do that once, and get more options:

```bash
streetloom convert district.osm district.xodr --bounds 10.76 106.65 10.78 106.67
```

| Option | Meaning |
|---|---|
| `--bounds` | south, west, north, east: cut out an area |
| `--left-hand` | people drive on the left |
| `--service` | also car parks and yards |
| `--tracks` | also farm and forest tracks |
| `--houses` | `real`: the buildings of the file; `made-up`: invented ones; `auto` (default): those of the file if it has at least 10 for every kilometre of road |

**Taken from the file:** the course of roads, lanes and turn lanes, one-way streets, speeds, pavements, parking, bridges, tunnels, water, ferries, fields, woods, parks and housing areas, dirt roads, roundabouts, lights, stop and give-way signs, crossings and turn restrictions.

**Filled in:** widths, radii of bends, the shape of junctions, and ramps up to bridges.

**Missing:** the height of the ground, cycle lanes, and `.pbf` files.

### Real buildings

Buildings stand where the file has them, with their outline and height. Without a height, 3.3 m are taken for every storey, and without storeys the height is guessed from the kind of building. The converter says how many were guessed.

The file does not say what a front looks like. Doors, windows, shops, balconies and colours are invented, in the style of town houses in Ho Chi Minh City. Courtyards are filled in, roofs are flat, and landmarks get no shape of their own. A building that reaches into a road or a pavement is cut back, or left out if little would remain.

A map with 25,000 buildings opens in about 20 seconds.

::: warning
OpenStreetMap data belongs to its contributors, under the Open Database Licence. When you share a converted map you must name the source and keep that licence. The converter writes both into the file.
:::

## OpenDRIVE

`.xodr` files give roads, lanes, markings, lights and signs. Houses, trees and objects are placed along them. Maps from other tools and real surveyed maps have been driven, among them two of Braunschweig by DLR and the samples of esmini.

Where a road ends and the car gets there, `truncated` is true and `info["flags"]` contains `TRIP_END`. Signs without a model are not shown, and a warning lists them when the map opens.

## Digital twins

A map of a real place gives you its road network and, where the file has them, its buildings at their true place, size and height. That is enough to test planning, traffic and lines of sight in a known street layout. It is not a copy of how the place looks: the fronts are invented.

To bring buildings from another source into any OpenDRIVE file, add one line for each to its `<header>`: the height in metres, then the corners in metres, in the coordinates of the map.

```xml
<userData code="building" value="14.5;120.00,40.00 126.00,40.00 126.00,58.00 120.00,58.00"/>
```

## The map as data

`env.map` holds lanes, connections, paint, crossings, lights and signs, and saves them as Lanelet2, OpenDRIVE or GeoJSON. Lanelet2 files can be driven, too. See [HD maps](hd-maps).

## Coordinates

Observations are in the frame of the car. For places on the map, use a world:

```python
import streetloom

env = streetloom.make(map="hills", cameras=None, device="cpu")
env.reset(seed=0)
world = env.world(0)
ox, oy = world.origin                       # where (0, 0) of the OpenDRIVE file lies
print(world.ego.x - ox, world.ego.y - oy)   # the car in the coordinates of the file
env.close()
```

`city` repeats: a car that leaves it on one side comes in on the other, and its `x` or `y` jumps by `env.map.size`. Everything in the frame of the car goes on without a jump. To compare places, take the short way round: `d - np.round(d / env.map.size) * env.map.size`. `hills`, `region` and maps of your own do not repeat (`env.map.repeats` is false).

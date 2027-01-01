title: HD maps
description: Lanes, how they connect, paint, crossings, lights and signs as data. Save them as Lanelet2, OpenDRIVE or GeoJSON, or survey them by laser.

![Left: what the LiDAR of a survey car collects. Right: the map of the same junction, with lanes in green, ways through the junction in yellow, crossings in violet and stop lines, lights and signs in red.](survey.webp)

```python
import streetloom

env = streetloom.make(map="hills", cameras=None, vehicles=10, pedestrians=5, device="cpu")
env.reset(seed=1)
print(env.map)

near = env.map.around(env.world(0).ego, 60)       # in the frame of the car: forward, left, up
for lane in near["lanes"][:3]:
    print(lane["id"], lane["turn"], lane["rule"], "leads to", lane["next"])
```

## What it holds

| Rows | Fields |
|---|---|
| `lanes` | centre line, width, speed limit, turn, rule (free, yield, stop, light), lanes before, after and beside, whether one may change over |
| `marks` | each line, crosswalk, stop line and arrow: type, colour, width, dashes, lanes on both sides |
| `crossings` | where people walk over, and the lanes they cross |
| `lights`, `signs` | place, direction, what the sign says, which lanes a light is for |

`around(car, radius)` or `around(car, box=(-30, 30, -15, 15))` cuts out what a network for vectorised maps should see. `near(x, y, radius)` gives the same in metres of the map. `streetloom.hdmap.topology(view)` gives lane-to-lane and lane-to-light matrices, and the format [`openlane`](labels) writes both for training.

## Save and load

```python
import os, tempfile

folder = tempfile.mkdtemp()
env.map.save(os.path.join(folder, "town.osm"))        # Lanelet2
env.map.save(os.path.join(folder, "town.xodr"))       # OpenDRIVE 1.7
env.map.save(os.path.join(folder, "town.geojson"))    # GeoJSON, WGS 84
env.close()

env = streetloom.make(map=os.path.join(folder, "town.osm"), cameras=None, device="cpu")     # and drive on it
env.close()
```

```bash
streetloom map city city.osm
streetloom map company.osm company.xodr       # from Lanelet2 to OpenDRIVE
```

Every `.osm` file is looked at: Lanelet2 maps are driven as they are, plain OpenStreetMap is [converted](maps#openstreetmap). A map that came from OpenStreetMap keeps its place on earth and its credit in every file you save. Maps made here have no place on earth. `origin=(lat, lon)` gives them one.

## Survey the road by laser

HD maps are drawn from point clouds that survey cars collect. `pointmap` collects one, with the class of each point, and the finished map is the truth to compare with:

```python
import os, streetloom, tempfile
from streetloom import pointmap

folder = tempfile.mkdtemp()
env = streetloom.make(map="hills", lidar=dict(real=True), cameras=None, device="cpu")
cloud = pointmap.build(env, seconds=5, seed=3)
cloud.save(os.path.join(folder, "town.las"))                 # or .pcd, .ply
cloud.top(cell=.05).save(os.path.join(folder, "tile"))       # from above: returned light, height and class, each with a world file for GIS
env.close()
```

With `real=True` paint returns more light than asphalt, as with a real LiDAR. Give the environment cameras with `outputs=("rgb", "depth")` and the points get colours. The place of the car is exact; add your own drift to test matching.

`streetloom.quality.maps(truth, yours)` measures a map that was drawn from it. See [Check labels](check-labels).

## Good to know

- The point cloud, `near` and saved files share one system, the metres of the map file. The rows of `env.map` itself are in metres of the city: subtract `env.map.origin` to get from one to the other.
- A saved lanelet has one line type for each border. Where the paint changes along a lane, the longest counts.
- Lanelet2 lets a car change lanes only where two lanes share a whole border. Lanes that run side by side for a part of their way are saved without that change.
- In a saved OpenDRIVE file, parking bays are a strip of even width between lane and pavement. They do not get narrower before a crosswalk, so the crosswalk there reaches farther when the file is opened again.
- Curves are sampled every half metre, straights every two.

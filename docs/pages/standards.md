title: Standards
description: OpenDRIVE, OpenSCENARIO, OpenLABEL, OpenCRG, OSI and Lanelet2, and how far each is supported.

| Standard | Content | Writes | Reads |
|---|---|---|---|
| ASAM OpenDRIVE (`.xodr`) | roads, lanes, paint, signs, lights | 1.7 | 1.4 and newer |
| ASAM OpenSCENARIO XML (`.xosc`) | what traffic does | 1.1 | 1.0 to 1.3 |
| ASAM OpenLABEL (`.json`) | labels of pictures, point clouds and scenes | 1.0 | boxes |
| ASAM OSI (`.osi`) | ground truth for other simulators | GroundTruth | no |
| ASAM OpenCRG (`.crg`) | surface of a road | text and binary | text and binary |
| Lanelet2 (`.osm`) | HD map with right of way | yes | yes |

Written OpenDRIVE, OpenSCENARIO and OpenLABEL files were checked against the official schemas, OpenDRIVE with its rules of XSD 1.1. OSI traces were read with the Python package of OSI 3.7.

## Play an OpenSCENARIO file

```python
import os, streetloom, tempfile
from streetloom import motion, openscenario

env = streetloom.make(map="hills", cameras=None, vehicles=20, pedestrians=10, device="cpu")
file = os.path.join(tempfile.mkdtemp(), "drive.xosc")
motion.record(env, seconds=5, seed=2)[0].save(file)
env.close()

s = openscenario.load(file)                       # your car is its first vehicle, or ego="name"
env = streetloom.make(map=s.map, scenario=s, vehicles=len(s.entities), pedestrians=20, cameras=None, device="cpu")
env.reset(seed=0)
for _ in range(20): env.step()
print(dict(s.skipped) or "everything in the file is supported")
env.close()
```

Your car starts where the file says and is then yours to drive. With `drive_ego=True` it follows the file as well.

**Understood:** places in the world, on roads and lanes and relative to others; speeds with their shapes, lane changes and offsets, trajectories, routes, appearing and vanishing; conditions on time, distance, headway, time to collision, speed and place, and on other parts of the storyboard; catalogs and parameters.

**Not understood:** trajectories other than polylines, expressions in `${...}`, controllers of other makers, and the DSL (OpenSCENARIO 2). What a file asks for and does not get is listed in `s.skipped`.

## Road surface as OpenCRG

```python
from streetloom import opencrg

env = streetloom.make(map="hills", cameras=None, device="cpu")
grid = opencrg.surface(env.map, [next(iter(env.map.lanes))], roughness="B")
grid.save(os.path.join(tempfile.mkdtemp(), "lane.crg"))
env.close()
```

The shape comes from the map. The roads here are smooth, so `roughness` adds one after ISO 8608, from `"A"`, very good, to `"D"`, poor. The simulator does not drive on these files; they are for tools that do.

## OpenLABEL

The format [`openlabel`](labels) labels pictures and LiDAR, `drive.save("drive.json")` whole drives. `streetloom.openlabel.read(file).boxes(frame)` gives the boxes of either, or of a file from elsewhere.

## Good to know

- An ego that the file leads keeps its speed to within about 0.5 m/s, since it is a car with an engine and tyres.
- The additional assertions of the OpenDRIVE schema (XSD 1.1) have not been checked.
- Lanelet2 maps with tags of your company open as long as lanelets, borders and the usual regulatory elements are there.

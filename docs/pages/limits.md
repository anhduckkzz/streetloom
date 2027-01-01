title: Limits
description: What is simplified or missing, so that you can judge what a result is worth.

## World

- The default city is a grid of right-angled junctions on flat ground. `region` has the variety.
- Land beside the roads rolls gently. There are no mountains.
- Ferries sail but take no cars.
- Maps from OpenStreetMap have no ground heights. Their houses stand where the real ones do, but the fronts are invented, and landmarks are plain blocks. Very short distances between junctions cause trouble: cars there brush each other now and then.
- All worlds of one environment share a map.

## Traffic

- People do not avoid each other.
- Others follow their lanes until they are hit. Only your own car has wheels, springs and an engine that are worked out, and only while you drive it. Others brake on ice as well as on asphalt.
- In bends too tight for two long vehicles the later one waits. Rarely, they still brush.
- A dent is a push into the body, up to 0.8 m at the front and 0.45 m at the side, four for each car. Doors, bonnets and wheels stay on. Parked cars that belong to the map, bicycles, motorbikes and cars lying on their roof get no dents.

- Traffic lights that are set by hand stay so in pictures, labels and forecasting data. OpenSCENARIO files carry the clock only.
- `slippery` patches cannot be seen in pictures.

## Agents

- Tools work on one world. For batches use the Python interface.
- `describe`, `road` and `find_actors` know everything, also what no camera sees. An agent that should drive by sight must be given `look` alone.
- The tasks are short and check one ability each. A high score does not mean that something can drive.

## Pictures

- It is a rendered world, and networks notice. Test on real data before you trust a number. [Neural rendering](neural-rendering) narrows the gap and does not close it.
- Spray, splashes and broken pieces are in the picture. Labels and depth leave them out, and nothing drives into the pieces.
- Reflections of what is outside the picture come from a simple stand-in for the surroundings.
- With `quality="light"` street lamps and headlamps cast no shadows. Otherwise the two strongest at each point do.
- The looks of cameras are set by eye, not measured on one device. JPEG stands in for all compression; there are no artefacts of video codecs.
- Fisheye pictures are resampled from ordinary projections.
- A rolling shutter bends the finished picture along the motion of each pixel. What was hidden at the middle of the exposure stays unknown. Labels are those of that middle.

## Labels and maps

- Riders, people and cars move as rigid bodies in the scene flow labels. Pictures of `flow` have the true motion.
- `kitti_flow` has no right picture.
- A Lanelet2 border has one type of line, also where the paint changes along it.
- OpenSCENARIO: no DSL, no clothoid or NURBS trajectories, no controllers of others. `skipped` lists what a file asked for in vain.
- Where worn paint is gone completely, a faint trace stays, as on many real roads.

## Sensors

- Events are computed once per step.
- A LiDAR pulse is six rays, and light is thrown on once at most. Two LiDARs do not disturb each other.
- Radar is made of points, not of waves: no antenna pattern, no raw signal.
- The errors of [satellite receivers](vehicle-sensors) do not depend on houses nearby.

## Platforms

- Tried on NVIDIA cards only: RTX 4060 Laptop and Tesla T4.
- There are packages for Windows and Linux on x86-64, not for macOS or ARM.
- The live window is for Windows.

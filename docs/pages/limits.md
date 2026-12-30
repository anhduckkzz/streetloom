title: Limits
description: What is simplified or missing, so that you can judge what a result is worth.

## World

- The default city is a grid of right-angled junctions on flat ground. `region` has the variety.
- Land beside the roads rolls gently. There are no mountains.
- Dirt roads look like dirt and drive like asphalt. Ferries sail but take no cars.
- Maps from OpenStreetMap have no ground heights and invented houses. Very short distances between junctions cause trouble: cars there brush each other now and then.
- All worlds of one environment share a map.

## Traffic

- People do not avoid each other.
- Others follow their lanes until they are hit. Only your own car has a model of tyres and engine.
- In bends too tight for two long vehicles the later one waits. Rarely, they still brush.
- Riders and people who fall go through prepared poses. Cars do not dent or roll over.

## Pictures

- It is a rendered world, and networks notice. Test on real data before you trust a number. [Neural rendering](neural-rendering) narrows the gap and does not close it.
- Reflections of what is outside the picture come from a simple stand-in for the surroundings.
- With `quality="light"` street lamps and headlamps cast no shadows. Otherwise the two strongest at each point do.
- The looks of cameras are set by eye, not measured on one device. JPEG stands in for all compression; there are no artefacts of video codecs.
- Fisheye pictures are resampled from ordinary projections.
- Pictures are taken at one instant. There is no rolling shutter.

## Labels and maps

- Riders, people and cars move as rigid bodies in the scene flow labels. Pictures of `flow` have the true motion.
- `kitti_flow` has no right picture.
- A Lanelet2 border has one type of line, also where the paint changes along it.
- OpenCRG surfaces are written and read, not driven on.
- OpenSCENARIO: no DSL, no clothoid or NURBS trajectories, no controllers of others. `skipped` lists what a file asked for in vain.
- Where worn paint is gone completely, a faint trace stays, as on many real roads.

## Sensors

- Events are computed once per step.
- Radar rays travel straight, without echoes over several surfaces.
- `imu` has no noise, and there is no GNSS. A few lines in a [sensor plugin](plugins) add either.

## Platforms

- Tried on NVIDIA cards only: RTX 4060 Laptop and Tesla T4.
- There are packages for Windows and Linux on x86-64, not for macOS or ARM.
- The live window is for Windows.

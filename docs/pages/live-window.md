title: Live window
description: A window for people, to try out a map or look at a scene. Programs do not need it.

`cargo build --release` also makes `streetloom-viewer.exe` for Windows, in `target/release`. Copy it to `bin/streetloom.exe`. It opens a window on the running city.

```bash
streetloom.exe
streetloom.exe --map region.xodr
streetloom.exe 1280x720
```

Drop an OpenDRIVE file on the window to drive on it. The city data is expected in `assets` beside the folder of the program.

The picture has exactly as many pixels as the window, up to 4K, so it stays sharp in full screen (F11) and on large monitors. If the graphics card cannot keep up, the window draws fewer pixels until it runs smoothly, and tries again when its size changes. With a size on the command line, such as `1280x720`, the picture keeps that size and is only enlarged.

The built-in driver drives until you take the wheel. Move the mouse to see the bar at the bottom: it has menus for the view, the sensors, what is shown and the weather. It hides when the mouse rests.

| Key | What it does |
|---|---|
| W A S D, arrows | drive |
| Hold S at rest | reverse |
| P | give the car back to the built-in driver |
| V | the next image: colour, depth, classes, instances, panoptic, motion, surfaces |
| B, M | 3D boxes, lane map |
| 6, 7 | sensor rigs, voxels |
| 8 | the LiDAR as it scans, with its rings around the car |
| 9 | all scans gathered into a map. Drag to turn 7, 8 and 9 |
| N, L | day or night, effects of the lens |
| Drag, wheel | look around, distance |
| H | the list of all keys |
| F11 | full screen |
| Esc | close |

On Linux and in notebooks use `streetloom render` for pictures and videos.

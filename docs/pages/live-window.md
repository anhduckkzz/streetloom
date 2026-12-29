title: Live window
description: A window for people, to try out a map or look at a scene. Programs do not need it.

`cargo build --release` also makes `streetloom-viewer.exe` for Windows, in `target/release`. Copy it to `bin/streetloom.exe`. It opens a window on the running city.

```bash
streetloom.exe
streetloom.exe --map region.xodr
streetloom.exe 1280x720
```

Drop an OpenDRIVE file on the window to drive on it. A smaller size helps slower graphics cards. The city data is expected in `assets` beside the folder of the program.

The built-in driver drives until you take the wheel. Move the mouse to see the bar at the bottom: it has menus for the view, the sensors, what is shown and the weather. It hides when the mouse rests.

| Key | What it does |
|---|---|
| W A S D, arrows | drive |
| Hold S at rest | reverse |
| P | give the car back to the built-in driver |
| 6, 7 | sensor rigs, voxels |
| N, L | day or night, effects of the lens |
| Drag, wheel | look around, distance |
| H | the list of all keys |
| Esc | close |

On Linux and in notebooks use `streetloom render` for pictures and videos.

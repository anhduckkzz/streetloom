title: Command line
description: Pictures, videos, datasets, maps and servers without writing code.

`streetloom` is installed together with the package. `python -m streetloom` does the same.

## Common jobs

```bash
streetloom names scenario                                       # what there is
streetloom render night.jpg --weather night_rain --size 1920x1080
streetloom render crash.mp4 --scenario pile_up --seconds 12     # needs streetloom[video]
streetloom render depth.png --output depth --map hills
streetloom search --policy my_driver:policy --out failures      # what makes a driver crash
streetloom convert district.osm district.xodr                   # OpenStreetMap to OpenDRIVE
streetloom map city city.osm                                    # the HD map as Lanelet2
streetloom motion drives --format waymo --worlds 32             # drives for motion forecasting
streetloom check out their_labels.json                          # how good labels are
streetloom export natural natural.engine --half                 # a network for TensorRT
streetloom tools                                                # functions for agents, and --format for a language model
streetloom task all --policy my_driver:policy --seeds 5         # goals and a score
streetloom api                                                  # the functions over HTTP
streetloom init run.toml && streetloom run run.toml --set env.weather=rain
```

Every command answers `--help`. A command that fails says why in one line and returns a number other than 0, so it can be used in scripts.

## All commands

::: auto commands

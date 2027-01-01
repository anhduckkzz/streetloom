title: MMDetection3D
description: 3D detection from LiDAR and cameras, with info files that MMDetection3D reads without a conversion step.

The format `mmdet3d` writes the tables of nuScenes and, next to them, the info files that MMDetection3D otherwise makes with `create_data.py`.

::: steps
### Write the dataset

```bash
streetloom dataset make data --rig nuscenes --formats mmdet3d --frames 500 --scenario all
```

The rig `nuscenes` has six cameras and a LiDAR in the places of the real car. Other [rigs](rigs) work too.

### Point the config at it

```python notest
train_dataloader = dict(dataset=dict(
    type="NuScenesDataset",
    data_root="data/nuscenes/",
    ann_file="nuscenes_infos_train.pkl",
    box_type_3d="LiDAR",
    data_prefix=dict(
        pts="samples/LIDAR_TOP",
        CAM_FRONT="samples/CAM_FRONT",
        # ... and the other cameras
    )))
```

The files for validation are in `nuscenes_infos_val.pkl`.

### Adapt the pipeline

Remove `LoadPointsFromMultiSweeps`: only whole frames are written, without sweeps between them.
:::

## What the files hold

| Part | Contents |
|---|---|
| Points | x, y, z, intensity and ring, in the frame of the LiDAR: x to its right, y forward, z up, as in nuScenes |
| Car | its origin is on the road below the rear axle |
| Boxes | as the rules of nuScenes ask: side mirrors are left out of the width. `obs["boxes"]` and the other formats count them |
| LiDAR boxes | centre, length, width, height, yaw, velocity, and the number of points inside |
| Camera boxes | the same objects in the frame of each camera, with 2D box, depth and attribute |
| Classes | the ten of the nuScenes detection task. Those that the simulator does not have stay empty |

::: warning
Without a LiDAR on the car, set `use_valid_flag=True`. Otherwise all boxes are dropped, because none contains any points.
:::

## What was tested

| Tool | Result |
|---|---|
| `NuScenesDataset` of MMDetection3D 1.4.0 | loads the LiDAR and the camera boxes |
| nuScenes devkit 1.2.0 | loads the tables, and 95 % of the labelled points lie in the boxes it computes |
| Training a 3D detector | not tried yet |

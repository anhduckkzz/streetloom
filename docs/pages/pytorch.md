title: PyTorch
description: Datasets for a DataLoader, read from files or made by the simulator while you train.

`streetloom.torch_data` has two datasets with the same items.

| Class | Pictures come from | Use it when |
|---|---|---|
| `Files` | a folder written by `streetloom dataset make` | you want the same data in every run, or read it more than once |
| `Live` | the simulator, during training | you want new pictures all the time and no files |

An item is a pair of a picture, `(3, height, width)` in 8 bit, and a target.

## From files

```bash
streetloom dataset make out --frames 500 --formats coco,maps --scenario all --weather random
```

```python notest
from torch.utils.data import DataLoader
from streetloom.torch_data import Files, collate

train = Files("out", "train", ("boxes", "masks"))
loader = DataLoader(train, batch_size=4, shuffle=True, collate_fn=collate)

for pictures, targets in loader:            # lists, as the detectors of torchvision take them
    print(pictures[0].shape, targets[0]["boxes"].shape)
    break
```

| Argument | Meaning |
|---|---|
| `split` | `"train"`, `"val"`, or `None` for both |
| `target` | one or several names from the table below |
| `classes` | names of the classes to keep, all unless given |
| `camera` | labels of the cameras to use |
| `where` | a function that gets a row of `frames.jsonl` and says whether to keep it |
| `transform` | a function that gets the picture and the target and returns both |

## From the simulator

```python notest
from torch.utils.data import DataLoader
from streetloom.torch_data import Live

fresh = Live(dict(worlds=4, cameras="front", width=640, height=360, scenario="all"), "semantic", frames=64)

for pictures, classes in DataLoader(fresh, batch_size=8):
    print(pictures.shape, classes.shape)    # (8, 3, 360, 640) and (8, 360, 640)
    break
```

The first argument holds settings of [`streetloom.make`](settings). `every` is the number of steps between two pictures, `frames` the number of items, endless unless given. The same `seed` gives the same items.

::: note
Each worker of a `DataLoader` opens a simulator of its own, with a seed of its own. Mind the memory of the GPU, or keep `num_workers=0`.
:::

## Targets

| Name | Contents | In files, needs |
|---|---|---|
| `boxes` | `boxes` as x0, y0, x1, y1, `labels` counted from 1, `track` | any format |
| `masks` | one mask for each object, and the boxes | `maps` |
| `boxes3d` | centre in the frame of the camera, length, width, height, rotation, and the camera matrix `K` | any format |
| `semantic` | class numbers of the simulator, one for each pixel | `maps` |
| `depth` | metres, 0 where nothing is | `maps` |

If you ask for `semantic` or `depth` alone, the target is that map. Otherwise it is a dict, and the `DataLoader` needs `collate_fn=collate`, because the number of objects differs between pictures.

## Read the files with other tools

COCO files work with the usual tools. `torchvision.datasets.CocoDetection`, Detectron2 and MMDetection read them as well.

```python notest
from pycocotools.coco import COCO

coco = COCO("out/annotations/instances_train.json")
for a in coco.loadAnns(coco.getAnnIds(imgIds=1)):
    box, mask, centre = a["bbox"], coco.annToMask(a), a["box3d"]["center"]    # the centre in metres: right, down, forward
```

Depth and classes are PNG files:

```python notest
import cv2, glob

for file in sorted(glob.glob("out/images/train/*.jpg")):
    name = file.replace("images", "depth", 1)[:-4] + ".png"
    metres = cv2.imread(name, cv2.IMREAD_UNCHANGED) / 256.                    # 16 bit; 0 where nothing is, as in the sky
    classes = cv2.imread(name.replace("depth", "semantic", 1), cv2.IMREAD_UNCHANGED)
```

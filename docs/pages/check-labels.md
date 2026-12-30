title: Check labels
description: Measure the work of annotators, of a labelling company or of a network against the truth, and see every mistake.

Have the pictures of a simulated data set labelled, by people or by a model, and compare. Nobody has to label them twice to know how good the work is.

```bash
streetloom check out labels_from_the_team.json --save report.json --draw mistakes --images out/images
streetloom check out from_the_team --recall 0.98 --precision 0.98 --iou 0.9      # exit code 1 if it is not good enough
```

Each side may be COCO, YOLO, Pascal VOC or OpenLABEL. Pictures are matched by file name. `--rename Pedestrian=person` translates class names.

```python
from streetloom import quality

truth = {"street_1": [dict(cls="car", box=[100, 80, 220, 160], id=1, score=None), dict(cls="person", box=[300, 60, 330, 150], id=2, score=None)]}
labels = quality.spoil(truth, seed=4, shift=4.)        # makes the mistakes that people make, to try this out
report = quality.compare(truth, labels)
print(report)
for e in report.errors: print(e["what"], e["cls"], e["box"])
print(report.passes(recall=.98, iou=.9))
```

| In the report | Meaning |
|---|---|
| `found`, `missed`, `extra` | matched one to one, from an overlap of 0.5 (`least`) |
| `wrong_class` | the right place, another name; `report.confusion` counts the pairs |
| `iou`, `offset` | mean overlap, and how many pixels edges are off |
| `ap50`, `ap` | average precision as COCO counts it, if labels have scores |
| `errors` | every mistake with picture and box, worst first |

`report.draw(images, folder)` paints mistakes into the pictures. `report.save(path)` keeps everything as JSON.

## Other kinds of labels

```python
import numpy as np

print(quality.masks(np.array([[0, 1], [1, 1]]), np.array([[0, 1], [0, 1]]))["miou"])                    # class pictures, or two folders of them
lane = [[(600, 300), (300, 700)]]
print(quality.lanes(lane, lane), quality.lanes(lane, lane, rule="culane"))                              # accuracy of TuSimple, F1 of CULane
border = [dict(cls="divider", points=np.array([[0, 0.], [30, 0.]]))]
print(quality.maps(border, [dict(border[0], points=border[0]["points"] + [0, .3])])["classes"])          # vector maps, by Chamfer distance
```

`quality.tracks("gt.txt", "result.txt")` gives MOTA, IDF1 and the number of switched identities for files of MOTChallenge.

## Good to know

- `ap` was compared with `pycocotools` and agrees. The other measures follow the published rules, written anew; for a paper use the original tools.
- How well people label rendered pictures tells you about their care and your instructions. Real pictures have difficulties of their own.

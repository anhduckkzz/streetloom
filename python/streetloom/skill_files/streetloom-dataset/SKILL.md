---
name: streetloom-dataset
description: Make, search and check labelled driving datasets with Streetloom (COCO, YOLO, KITTI, nuScenes, video, questions for vision-language models and more). Use when asked for synthetic driving images, labels or hard cases.
---

# Make a dataset

Ask for the format and the number of frames if they are not given. List formats with `streetloom names dataset_formats` and hard cases with `streetloom names hard_cases`.

```sh
streetloom dataset make out --frames 300 --formats coco yolo --weather random --scenario surprises
streetloom dataset find out --classes person --nearer 15
```

With tools: `make_dataset(name="out", frames=300, formats=["coco"])`, `find_frames(name="out", classes=["person"], nearer=15)`. `case="hidden_person"` keeps only frames that are hard in this way.

Check before you hand it over:

1. Make 5 frames first and look at two of the pictures with their boxes.
2. Count objects for each class; a rare class needs a scenario or a hard case.
3. Say that the pictures are rendered, and that a network trained on them has to be tested on real data.

Everything the simulator can label is exact. To judge labels that somebody else made for the same pictures use `check_labels` or `streetloom check`.

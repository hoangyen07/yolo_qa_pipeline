# Metric cross-check

The project's own precision and recall are compared with Ultralytics' `model.val()` on the 50 golden images, using `yolo26n` and an IoU threshold of 0.5.

```bash
python -m scripts.cross_check_metrics
```

| Method | Precision | Recall |
|---|---|---|
| Project, all objects, confidence 0.25 | 0.773 | 0.383 |
| Project, all objects, confidence 0.132 | 0.627 | 0.496 |
| Project, class average, confidence 0.132 | 0.575 | 0.583 |
| Ultralytics | 0.601 | 0.612 |

## Why the numbers differ

1. **Confidence threshold.** Ultralytics reports precision and recall at the confidence with the best mean F1, which is 0.132 here. A lower threshold finds more objects and adds more false positives.
2. **Averaging.** Ultralytics scores each of the 71 labelled classes and takes the mean, so a class with one object counts as much as `person`. Counting all objects together favours common classes.
3. **Reading from a curve.** Ultralytics interpolates each class's precision and recall curve. A class with no detection above the threshold gets a precision of 1 there, but 0 in this project. Counting Ultralytics' own matches directly, without the curve, gives 0.553 and 0.583, close to the project's class average.

The small gap that remains after these steps comes from the detections and matching: validation pads images differently, and matches pairs by highest IoU first instead of highest confidence first.

## What is tested

`tests/integrations/test_model_evaluation.py` requires the class average to stay within 0.05 of Ultralytics. A bug in box conversion, matching or counting would normally push it further away.

The regression gate uses mAP from Ultralytics. This check covers precision and recall only.

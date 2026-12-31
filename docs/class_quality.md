# Critical class quality

An average over all classes can hide a failure in one that matters. The gate therefore also judges a short list of critical classes separately. The list assumes a traffic use case: `person`, `car` and `truck`.

## Why one average is not enough

`yolo26n` on the golden set, which has 399 objects in 71 classes:

| Recall | Value | Every ... weighs the same |
|---|---|---|
| Macro | 0.612 | class |
| Micro | 0.522 | object |
| `person` (91 objects) | 0.758 | |
| `car` (38 objects) | 0.132 | |

Neither average shows that most labelled cars are missed. Macro recall counts a class with one object as much as `person`. Micro recall is dominated by the common classes: `person` alone is 23% of the objects.

## Rules

Limits are in `configs/quality_thresholds.json` and apply to both datasets.

| Check | Limit |
|---|---|
| Labelled objects needed to judge a class | 20 |
| Largest drop in recall or AP50 from the baseline | 0.05 |
| Lowest recall for `person` | 0.60 |
| Lowest recall for `car` and `truck` | 0.10 |

| Status | Meaning | Gate |
|---|---|---|
| PASSED | Within every limit | Passes |
| FAILED | A limit was broken, or the class or its score is missing or invalid | Fails |
| NOT ENOUGH DATA | Fewer than 20 objects, so not judged | Does not fail, but is shown |

The minimum of 20 objects follows from the allowed drop: with 20 objects, missing one more changes recall by 0.05. `truck` has 6 objects in golden and 12 in COCO128, so its quality is currently unknown. Judging it needs more labelled images.

## Limitations

- **The recall floors are not product requirements.** They sit just below what the pretrained model reaches and only catch a collapse. A recall of 0.132 for `car` would not be acceptable in a real traffic system.
- **The confidence threshold moves.** Ultralytics reports recall at the confidence with the best mean F1, so recall can change because that threshold shifted. AP50 does not depend on one threshold and is gated as well.

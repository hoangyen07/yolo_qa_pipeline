# Golden dataset

**Version 1.0.0** · 50 images · 399 labelled objects · 71 of the 80 COCO classes

A small, fixed set used to detect when a model change makes detection worse.
Compare its scores with the stored baseline. Do not read them as real-world
accuracy: the images come from COCO's training set, which the pretrained model
has already seen.

## Contents

| Path | Contents | In Git |
|---|---|---|
| `labels/` | One YOLO label file per image | Yes |
| `manifest.json` | Version, object counts, smoke selection and SHA-256 checksums | Yes |
| `images/` | JPEG images copied from COCO128 | No |

Fetch the images from the repository root:

```bash
python -m scripts.prepare_golden
```

## Selection

`scripts/suggest_golden.py` proposed 50 varied images from COCO128. Four were
rejected in review and replaced with images that restored the lost classes.

| Condition | Rule | Images |
|---|---|---|
| Background | No labelled objects | 2 |
| Dark | Mean gray level below 80 (0–255) | 6 |
| Crowded | 15 or more objects | 9 |
| Small objects | 3 or more objects under 32×32 px | 18 |
| Overlap | Two boxes with IoU of 0.3 or more | 19 |

An image can meet several conditions. The model's recall is [checked for each of
them](../../../docs/test_tiers.md#critical-scenarios).

**Smoke set:** 16 of these images are marked `"smoke": true` in the manifest and
run on every pull request. They cover 43 classes and each condition above, and
exclude the images with known label issues.

Rejected images:

| Image | Reason |
|---|---|
| 000000000196 | Bowls, plates and food too ambiguous to label consistently |
| 000000000544 | Hundreds of unlabelled spectators |
| 000000000560 | Computer-generated scene with unclear labels |
| 000000000564 | Most of the chairs are unlabelled |

## Label format

One object per line, with box values divided by the image size:

```text
class_id center_x center_y width height
```

Class IDs follow the 80-class COCO order used by Ultralytics. An empty file
means a background image, so a missing file is always an error.

## Labelling rules

See [annotation_guidelines.md](annotation_guidelines.md). Version 1 keeps the
original COCO128 labels, so the guidelines apply to the review and to future
corrections.

## Known label issues

Labels were reviewed manually, after an AI-assisted first pass that flagged
possible problems. These images have visible but unlabelled objects, kept
unchanged in version 1:

| Image | Missing |
|---|---|
| 000000000110 | Cutlery, bottom left |
| 000000000127 | Potted plant, left |
| 000000000149 | Distant people, left |
| 000000000294 | Microwave or oven, bottom centre |
| 000000000332 | Dining table |
| 000000000436 | Bottle, bottom |
| 000000000446 | Two potted plants, right wall |
| 000000000540 | Small vehicles on the roads |

A model that finds these objects is counted as wrong, which lowers its
precision. Other images have minor doubts, mostly tiny or blurred background
objects.

## Changing the dataset

1. Edit the labels and update this file, including the version: patch for label
   fixes, minor for added or removed images, major for new labelling rules.
2. Rebuild the manifest and the dataset fingerprints from the repository root:

   ```bash
   python -m scripts.update_manifest --version X.Y.Z
   python -m scripts.update_assets_manifest
   ```

3. Run `pytest tests/data`.
4. Create new baselines. Scores from different versions are not comparable.

   ```bash
   python -m scripts.evaluate_model --dataset smoke --save-baseline --reason "what changed"
   python -m scripts.evaluate_model --dataset golden --save-baseline --reason "what changed"
   python -m scripts.evaluate_scenarios --save-baseline --reason "what changed"
   ```

## Licence

The images come from Flickr through COCO, and each keeps its own licence. For
that reason they are not redistributed here. Check the
[COCO terms of use](https://cocodataset.org/#termsofuse) before reusing them.

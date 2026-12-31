# Data quality gate

Model scores are only as reliable as the labels behind them. If a label file is
emptied by mistake, every correct detection in that image counts as a false
positive, and the model appears to get worse although nothing about it changed.

The data checks run before any model evaluation. If they fail, evaluation should
not start, because its scores would not mean anything.

```mermaid
flowchart LR
    C[Change] --> D{Data checks<br/>pass?}
    D -->|no| X[Stop: fix the data]
    D -->|yes| M[Evaluate the model]
    M --> R{Within<br/>baseline?}
    R -->|no| Y[Stop: model regression]
    R -->|yes| P[Pass]
```

The checks never load the YOLO model and take well under a second.
`python -m scripts.evaluate_model --dataset golden` enforces this order: it stops
before scoring if the dataset is damaged. The CI workflow is planned.

## Two kinds of quality

| | Question | Checked by |
|---|---|---|
| Structural | Is the file complete and well formed? | Automated tests |
| Semantic | Does the label describe the image correctly? | Review with the [annotation guidelines](../assets/datasets/golden/annotation_guidelines.md) |

A box with valid numbers around the wrong object passes every structural check.
The known semantic issues are listed in
[DATASET.md](../assets/datasets/golden/DATASET.md#known-label-issues).

## What is checked

| Level | Checks |
|---|---|
| Label line | Five values, class ID 0–79, finite numbers, positive size, box inside the image |
| Label file | No duplicate lines, expected object count, checksum |
| Image | Can be decoded, checksum |
| Dataset | Every image has a label and the reverse, no unlisted files, 50 golden and 16 smoke images |

## Fault injection

Each fault is introduced into a small valid dataset, and the validator must
report it: missing label, missing image, orphan label, invalid class, box
outside the image, emptied label, moved box, truncated image, replaced image and
duplicate manifest entry.

## Results

Golden dataset 1.0.0, run on 30 December 2026 (macOS, Python 3.13):

| Suite | Result |
|---|---|
| Label parsing and validation (`tests/unit/test_labels.py`) | 21 passed |
| Golden dataset integrity (`tests/data/test_golden_dataset.py`) | 60 passed |
| Fault injection (`tests/data/test_fault_injection.py`) | 12 passed |
| Full test suite | 259 passed |

```bash
python -m scripts.prepare_golden   # once, to fetch the images
pytest tests/data tests/unit/test_labels.py
```

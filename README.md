# YOLO QA Pipeline

**A quality gate for object detection models: every pull request is scored on accuracy and speed before it can merge.**

A change to a detection model can pass every unit test and still make the model worse. A smaller input size, a different confidence threshold or a dependency upgrade can quietly lower accuracy or slow inference down. This project treats model quality as something CI can test: it compares each change with a stored baseline and fails the build when the model regresses.

**Target:** a pass/fail verdict with a metrics report on every PR, in 4 minutes or less.

> **Status: in development.** Inference, detection metrics, dataset checks and the accuracy and performance gates run locally today. The components below are the target design; the [roadmap](#roadmap) shows what is built.

## How it works

```mermaid
flowchart LR
    PR[Pull request] --> U[Unit tests]
    PR --> S[Smoke set<br/>16 images]
    M[Merge to main<br/>or full-test label] --> G[Golden set<br/>50 images]
    N[Nightly] --> C[COCO128<br/>+ stress test]
    S --> E[Evaluate and compare<br/>with the set's baseline]
    G --> E
    C --> E
    U --> R{Pass?}
    E --> R
    R -->|yes| P[Green check<br/>+ metrics table]
    R -->|no| F[Build fails]
```

### Test tiers

Fast feedback on PRs, deeper checks where time matters less.

| Tier | Data | Runs on |
|---|---|---|
| Smoke | 16 images drawn from the golden set | Every PR |
| Golden | 50 COCO128 images with manually reviewed labels | Merge to `main`, or a PR labelled `full-test` |
| Nightly | All 128 COCO128 images, plus a stress test | Every night |

The golden set deliberately includes small objects, crowded scenes, occlusion and low light.

### What gets measured

| Area | Checks |
|---|---|
| Accuracy | Precision, recall and mAP (mean average precision) against a baseline |
| Data | Invalid labels, dataset version and checksum |
| Speed | p50/p95 latency and FPS, measured after warm-up |
| Resources | CPU and RAM use, including RAM growth over a 10–15 minute stress run |

## Design decisions

- **Core metrics are written from scratch.** IoU (box overlap), box matching, precision and recall get their own code and unit tests, then a cross-check against Ultralytics' `model.val()`. The [remaining differences are explained](docs/metric_cross_check.md).
- **Critical classes are gated on their own.** An average over 71 classes can hide a collapse in one that matters. Classes with too few labelled objects are reported as [not enough data](docs/class_quality.md) instead of passed.
- **Each dataset has its own baseline.** Scores from different image sets are not comparable.
- **Scores detect regressions, not real-world accuracy.** COCO128 comes from COCO's training images, which the pretrained model has already seen, so absolute scores will look optimistic. What matters is the change from the baseline.
- **mAP is never averaged across data splits.** Predictions are merged first, then mAP is computed once.
- **Speed tests run alone.** Parallel jobs on the same machine would distort latency.
- **Latency is only compared within the same environment.** A laptop result says nothing about a CI runner.
- **The gate itself is tested.** Dropping the input size (`imgsz`) to 160 is a deliberate regression that must turn the build red.

## Example: a confident mistake

On a test photo of a car, a woman and a marble statue, `yolo26n` at `conf=0.7` returned:

| Detection | Confidence | Correct? |
|---|---|---|
| person (the statue) | **0.89** | No, false positive |
| person (the woman) | 0.88 | Yes |
| car | 0.76 | Yes |

The false positive has the highest score of the three, so no confidence threshold can remove it without also losing the correct detections. COCO has no statue class, and confidence is not accuracy. That is why this pipeline scores models against labelled data.

## Getting started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.prepare_model   # fetch the model weights
python -m scripts.prepare_golden  # fetch the golden images
pytest
```

Compare the model with the accuracy baseline of a dataset (COCO128 by default):

```bash
python -m scripts.evaluate_model                   # exits with 1 if accuracy regressed
python -m scripts.evaluate_model --dataset golden  # checks the labels first
python -m scripts.evaluate_model --imgsz 160       # deliberate regression, must fail
```

Measure speed and resource use ([results](docs/performance.md)). Normal `pytest` runs skip these tests:

```bash
pytest -m perf    # 100 inferences
pytest -m stress  # 60 seconds of constant load
```

## Project structure

```text
├── assets/
│   ├── models/         # Model weights (not committed)
│   └── datasets/
│       ├── golden/     # Reviewed golden set
│       └── samples/    # Sample images for functional tests
├── baselines/          # Accepted scores for each dataset
├── configs/            # Quality thresholds
├── scripts/            # Model evaluation and dataset preparation
├── src/                # Inference, metrics, data checks and quality gate
├── tests/
│   ├── unit/           # Metric logic
│   ├── data/           # Label and dataset checks
│   ├── functional/     # Model loads and returns valid output
│   ├── integrations/   # Prediction, matching and metrics together
│   ├── regression/     # Accuracy against the baseline
│   ├── robustness/     # Difficult or unusual inputs
│   └── perf/           # Latency, FPS and memory
└── docs/
```

## Roadmap

**Evaluation**
- [x] Single-image inference with pinned dependencies
- [x] IoU, box matching, precision and recall, with unit tests
- [x] Golden dataset with labelling rules, version and checksum
- [x] Label validation and mAP regression tests

**Automation**
- [x] Latency, FPS, CPU and RAM benchmarks with a JSON report
- [ ] CPU Docker image and one test command shared by local runs and CI
- [ ] GitHub Actions quality gate with a metrics summary on each PR

**Optimization**
- [ ] Docker layer, model and dataset caching
- [ ] Separate smoke, golden and nightly workflows, with smoke in 4 minutes or less
- [ ] Stress test with RAM tracking over time
- [ ] PyTorch vs. ONNX comparison on mAP and latency

## Tech stack

**In use:** Python, PyTorch, Ultralytics YOLO26, pytest, psutil

**Planned:** Docker, GitHub Actions, ONNX

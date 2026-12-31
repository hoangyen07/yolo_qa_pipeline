# YOLO QA Pipeline

**A quality gate for object detection models: every pull request is scored on accuracy and speed before it can merge.**

A change to a detection model can pass every unit test and still make the model worse. A smaller input size, a different confidence threshold or a dependency upgrade can quietly lower accuracy or slow inference down. This project treats model quality as something CI can test: it compares each change with a stored baseline and fails the build when the model regresses.

**Target:** a pass/fail verdict with a metrics report on every PR, in 4 minutes or less.

> **Status: in development.** Every pull request runs the tests and the accuracy gate, on more images if the change is risky. The speed tests run every night. The components below are the target design; the [roadmap](#roadmap) shows what is built.

## How it works

```mermaid
flowchart LR
    PR[Low-risk<br/>pull request] --> U[Unit tests]
    PR --> S[Smoke set<br/>16 images]
    M[Risky pull request<br/>or merge to main] --> G[Smoke + golden set<br/>+ COCO128]
    N[Nightly] --> C[All of these<br/>+ speed and stress]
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
| Smoke | 16 images drawn from the golden set | Low-risk PRs, and as part of the other tiers |
| Full | Smoke, plus 50 golden images with manually reviewed labels and all 128 COCO128 images | [Other PRs](docs/test_tiers.md#risk-based-selection) and pushes to `main` |
| Nightly | Full, plus performance and stress tests | Every night |

The golden set deliberately includes small objects, crowded scenes, occlusion and low light. Recall in [each of these situations](docs/test_tiers.md#critical-scenarios) has its own check.

### What gets measured

| Area | Checks |
|---|---|
| Accuracy | Precision, recall and mAP (mean average precision) against a baseline |
| Data | Invalid labels, dataset version and checksum |
| Assets | [SHA-256 of the model and a fingerprint of each dataset](docs/caching.md), verified before inference |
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
./run_tests.sh                    # smoke suite
```

Compare the model with the accuracy baseline of a dataset (COCO128 by default):

```bash
python -m scripts.evaluate_model                   # exits with 1 if accuracy regressed
python -m scripts.evaluate_model --dataset golden  # checks the labels first
python -m scripts.evaluate_model --imgsz 160       # deliberate regression, must fail
```

### Test suites

`run_tests.sh` runs the same way locally and in Docker. It writes [reports](#reports) to `reports/`.

| Command | Runs |
|---|---|
| `./run_tests.sh` or `./run_tests.sh smoke` | Unit, data and functional tests, and accuracy on the 16 smoke images |
| `./run_tests.sh full` | Smoke, plus accuracy on the golden set and COCO128, and the critical scenarios |
| `./run_tests.sh nightly` | Full, plus performance and stress |
| `./run_tests.sh performance` | 100 inferences: latency, FPS, CPU and memory ([results](docs/performance.md)) |
| `./run_tests.sh stress` | 60 seconds of constant load |

Exit codes: 0 passed, 1 tests or quality gate failed, or files or results are missing, 2 unknown suite, 5 no tests collected.

### Reports

| File in `reports/` | Contents |
|---|---|
| `summary.md` | Result, problems and score tables, for people |
| `quality-report.json` | Scores, baselines, thresholds and gate result, for tools |
| `<suite>.xml` | Every test in JUnit format |
| `<suite>.log` | Log of the run |

For a pull request, the summary is posted as a comment and shown on the page of the workflow run ([example](https://github.com/hoangyen07/yolo_qa_pipeline/pull/5)). All files can be downloaded there as `quality-reports`, for 14 days.

A run only passes if the reports prove it: missing, damaged or invalid scores fail the gate even when every test passed.

### Docker

The image contains the code and the CPU build of PyTorch. The model and images are mounted read-only, so fetch them first with the two `prepare` commands above.

```bash
docker build -t yolo-qa .
mkdir -p reports
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/assets/models:/app/assets/models:ro" \
  -v "$PWD/assets/datasets/golden/images:/app/assets/datasets/golden/images:ro" \
  -v "$PWD/reports:/app/reports" \
  yolo-qa smoke
```

The `full` suite also needs COCO128. Ultralytics keeps it in `../datasets` by default, so add:

```bash
  -v "$PWD/../datasets/coco128:/app/datasets/coco128:ro" \
```

See [docs/docker.md](docs/docker.md) for a comparison of local and Docker results.

### CI

Every pull request to `main` builds the Docker image and runs the smoke or full suite, a required check on `main`. The whole job took about 1 minute with the smoke suite and 1.6 minutes with the full suite. The scores are posted as a comment on the pull request.

The gate was tried on one valid change and two deliberately bad ones. GitHub blocked both bad ones from merging:

| Pull request | Change | Result |
|---|---|---|
| [#1](https://github.com/hoangyen07/yolo_qa_pipeline/pull/1) | Adds the workflow | [Passed](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52917788326) |
| [#2](https://github.com/hoangyen07/yolo_qa_pipeline/pull/2) | Adds a failing test | [Failed](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52918283930) |
| [#3](https://github.com/hoangyen07/yolo_qa_pipeline/pull/3) | Lowers `imgsz` from 640 to 160 | [Failed](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52918331463) |

To reproduce a result, run the suite shown in the comment, such as `./run_tests.sh smoke`. See [docs/ci.md](docs/ci.md) for the checks and limits, and [docs/caching.md](docs/caching.md) for how cached files are verified.

## Project structure

```text
├── assets/
│   ├── assets_manifest.json  # Checksums of the model and datasets
│   ├── models/         # Model weights (not committed)
│   └── datasets/
│       ├── golden/     # Reviewed golden set
│       └── samples/    # Sample images for functional tests
├── baselines/          # Accepted scores for each dataset
├── configs/            # Quality and performance thresholds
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
├── docs/
├── Dockerfile          # CPU test environment
└── run_tests.sh        # One command for every test suite
```

## Roadmap

**Evaluation**
- [x] Single-image inference with pinned dependencies
- [x] IoU, box matching, precision and recall, with unit tests
- [x] Golden dataset with labelling rules, version and checksum
- [x] Label validation and mAP regression tests

**Automation**
- [x] Latency, FPS, CPU and RAM benchmarks with a JSON report
- [x] CPU Docker image and one test command shared by local runs and CI
- [x] GitHub Actions quality gate, required on each PR
- [x] Metrics summary on each PR

**Optimization**
- [x] Model and dataset caching in CI, verified by checksum
- [x] Smoke, full and nightly test tiers, with pull requests checked in 4 minutes or less
- [ ] Stress test with RAM tracking over time
- [ ] PyTorch vs. ONNX comparison on mAP and latency

## Tech stack

**In use:** Python, PyTorch, Ultralytics YOLO26, pytest, psutil, Docker, GitHub Actions

**Planned:** ONNX

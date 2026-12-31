# Test tiers

Every test belongs to one tier, and each tier includes the ones before it.

| Tier | Adds | Tests | Runs on |
|---|---|---|---|
| `smoke` | Unit, data and functional tests, accuracy on the 16 smoke images | 530 | Low-risk pull requests |
| `full` | Accuracy and critical scenarios on the 50 golden images, accuracy on COCO128 | 558 | Other pull requests, pushes to `main` |
| `nightly` | Latency, FPS, CPU, memory and 60 seconds of constant load | 575 | Every night |

```bash
./run_tests.sh smoke
./run_tests.sh full
./run_tests.sh nightly
pytest -m critical      # only the critical scenarios
```

- `tests/perf`, the golden and the COCO128 tests carry their tier as a marker. A test without one is put in `smoke`, so a forgotten marker makes a test run too often instead of never.
- A test with two tiers stops the run, and so does a misspelled marker (`--strict-markers`).
- In `nightly`, the performance tests run first. After the evaluations the process holds hundreds of MB more, which distorted the memory results when they ran last.

## Risk-based selection

For a pull request, [`src/suite_selector.py`](../src/suite_selector.py) reads the list of changed files:

| Changed files | Suite |
|---|---|
| Only documentation, unit, data, functional or performance tests, or speed measurement code | `smoke` |
| Anything else, such as inference, metrics, labels, baselines, thresholds, dependencies or CI | `full` |
| A file without a rule, or no list at all | `full` |

Only low-risk files are listed, so a new file gets the full suite until someone decides otherwise. The run page shows the suite and the files that made `full` necessary.

A slowdown is not found on the pull request, but in the next nightly run.

## Critical scenarios

An average can hide a model that got worse in the situations that matter most. The golden set therefore has a recall per scenario, compared with [its own baseline](../baselines/yolo26n_golden_scenarios.json):

| Scenario | Rule | Images | Objects | Baseline recall |
|---|---|---|---|---|
| Dark | Mean gray level below 80 | 6 | 58 | 0.414 |
| Crowded | 15 or more objects | 9 | 197 | 0.183 |
| Small | 3 or more objects under 32×32 px | 18 | 283 | 0.279 |
| Overlap | Two boxes with IoU of 0.3 or more | 19 | 219 | 0.297 |
| Background | No objects | 2 | 0 | no false positives allowed |

Recall is measured at confidence 0.25 and IoU 0.5, over all objects in the images of the scenario. It may drop by at most 0.05. An image can belong to several scenarios. With 58 objects, the dark scenario can lose two before it fails, so it is the least certain of them.

```bash
python -m scripts.evaluate_scenarios
python -m scripts.evaluate_scenarios --save-baseline --reason "what changed"
```

### Demo: a failing critical test

With `IMAGE_SIZE = 320` instead of 640 in `scripts/evaluate_model.py`, inference is about twice as fast, but `./run_tests.sh full` ends with exit code 1:

| Scenario | Baseline recall | Recall at 320 | Result |
|---|---|---|---|
| Dark | 0.414 | 0.224 | Failed |
| Crowded | 0.183 | 0.117 | Failed |
| Small | 0.279 | 0.173 | Failed |
| Overlap | 0.297 | 0.242 | Failed |
| Background | no false positives | no false positives | Passed |

## No repeated evaluation

Each dataset is evaluated once per input size and run. Tests share the result through the `evaluate_once` and `golden_samples` fixtures in [`conftest.py`](../conftest.py). A second evaluation at 160 px is intended: it proves that the gate fails for a worse model. The smoke images are evaluated apart from the golden set, because mAP of a subset cannot be derived from the whole.

## Duration

Test suites measured on 31 December 2026 on an Apple M4 Pro, one run each:

| Suite | Local | Docker |
|---|---|---|
| `smoke` | 7 s | 5 s |
| `full` | 12 s | 22 s, including the COCO128 download |
| `nightly` | 76 s | not measured |

On GitHub, one run each, with the model and golden images from the cache where available:

| Suite | Tests | Whole job |
|---|---|---|
| [`smoke`](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52929664090) | 7 s | 1 min 1 s |
| [`full`](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52929499270) | 28 s | 1 min 38 s |
| [`nightly`](https://github.com/hoangyen07/yolo_qa_pipeline/actions/runs/52930465157) | 1 min 40 s | 2 min 45 s |

`smoke` and `full` are within the 4-minute target for pull requests. Most of the time goes into building the image. The first nightly run also passed the performance limits for Docker. They were not chosen for GitHub runners and are wide, so they catch only severe slowdowns.

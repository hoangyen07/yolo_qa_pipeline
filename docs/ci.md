# CI quality gate

[`pr-quality-gate.yml`](../.github/workflows/pr-quality-gate.yml) runs on every pull request to `main`, and by hand from the Actions tab.

```mermaid
flowchart LR
    B[Build the<br/>CPU image] --> F[Fetch model<br/>and images] --> S[run_tests.sh smoke] --> U[Upload reports]
```

- The smoke step is stopped after 4 minutes, and the whole job after 15.
- A new push cancels the previous run of the same pull request.
- `smoke.xml` and `smoke.log` are uploaded even when tests fail.

## What can fail a pull request

| Check | Example |
|---|---|
| Unit, data, functional and integration tests | A changed label no longer matches its checksum |
| Regression: compared with `baselines/yolo26n_smoke.json` | mAP50 drops by more than 0.02 |
| Acceptance: fixed minimums | mAP50 is below 0.60, or recall for `person` is below 0.60 |

The regression check follows the baseline; the acceptance check does not. If the baseline were lowered step by step, the minimum would still stop it.

The smoke set is the 16 images marked `"smoke": true` in the golden manifest. It has its own baseline, because scores from different images are not comparable. It holds 26 people but only 2 cars and 1 truck, so `person` is the only critical class it can judge. The full suite covers `car`.

## Reproduce a CI result locally

```bash
./run_tests.sh smoke
python -m scripts.evaluate_model --dataset smoke  # prints the score table
```

To use the same environment as CI, follow the [Docker instructions](../README.md#docker).

## Check that the gate blocks a merge

A gate that has never failed is unproven. Use two throwaway branches, and never merge them:

| Branch | Change | Expected |
|---|---|---|
| `demo/failing-test` | Add a test with `assert False` | Failed, reports uploaded |
| `demo/model-regression` | `IMAGE_SIZE = 160` in `scripts/evaluate_model.py` | Failed on mAP and `person` recall |

A failed run only blocks merging if GitHub requires it: **Settings → Rules → Rulesets → New branch ruleset**, target `main`, enable **Require status checks to pass**, and add `Smoke quality gate`. The check can be selected after it has run once.

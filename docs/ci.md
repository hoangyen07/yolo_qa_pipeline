# CI quality gate

[`pr-quality-gate.yml`](../.github/workflows/pr-quality-gate.yml) runs on every pull request to `main`, on every push to `main`, and by hand from the Actions tab.

```mermaid
flowchart LR
    P[Choose<br/>the suite] --> B[Build the<br/>CPU image] --> F[Restore or fetch,<br/>then verify<br/>model and images] --> S[run_tests.sh<br/>smoke or full] --> U[Upload reports] --> C[Comment metrics<br/>on the PR]
```

- Low-risk changes run the smoke suite, all others the full suite. See [how it is chosen](test_tiers.md#risk-based-selection). The check keeps its name, `Smoke quality gate`, because the branch rules require it by that name.
- [`nightly.yml`](../.github/workflows/nightly.yml) runs the nightly suite on `main` every night, and by hand.
- The test step is stopped after 4 minutes, and the whole job after 15.
- The model and the images are [cached](caching.md). Restored files are verified by checksum before use.
- A new push cancels the previous run of the same pull request.
- The reports are uploaded even when tests fail.
- The gate result is in `quality-report.json`. Missing, damaged or invalid scores (such as NaN) count as failed, so a run without an accuracy check cannot turn green.
- `summary.md` is shown on the run page and as one comment on the pull request, updated on every push. It lists failed tests, scores against the baseline and critical classes.
- The comment comes from a separate job. It has write access to pull requests but runs no code from them. Pull requests from forks get the run page only.

## What can fail a pull request

| Check | Example |
|---|---|
| Unit, data, functional and integration tests | A changed label no longer matches its checksum |
| Regression: compared with `baselines/yolo26n_smoke.json` | mAP50 drops by more than 0.02 |
| Proof: the scores exist and are valid | The accuracy tests were removed or skipped |
| Acceptance: fixed minimums | mAP50 is below 0.60, or recall for `person` is below 0.60 |

The regression check follows the baseline; the acceptance check does not. If the baseline were lowered step by step, the minimum would still stop it.

The smoke set is the 16 images marked `"smoke": true` in the golden manifest. It has its own baseline, because scores from different images are not comparable. It holds 26 people but only 2 cars and 1 truck, so `person` is the only critical class it can judge. The full suite covers `car`, and checks the [critical scenarios](test_tiers.md#critical-scenarios).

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

import json

import pytest

from src.quality_report import build_quality_report

THRESHOLDS = {
    "max_drop": {"map50": 0.02},
    "min_score": {"map50": 0.4},
    "scenarios": {"max_drop": 0.05, "max_false_positives": {"background": 0}},
    "critical_classes": {
        "min_support": 20,
        "max_drop": {"recall": 0.05},
        "min_recall": {"person": 0.6},
    },
}
SCORES = {
    "model": {"name": "model.pt"},
    "dataset": "smoke",
    "dataset_version": "1.0.0",
    "dataset_fingerprint": "abc",
    "settings": {"imgsz": 640},
    "metrics": {"precision": 0.7, "map50": 0.5},
    "classes": {"person": {"support": 26, "recall": 0.8}},
}
PASSING = '<testcase classname="a" name="ok"/>'
FAILING = '<testcase classname="a" name="bad"><failure/></testcase>'
SKIPPED = '<testcase classname="a" name="later"><skipped/></testcase>'


class Run:
    """The files left behind by a test run, valid unless changed."""

    def __init__(self, folder):
        self.reports = folder / "reports"
        self.baselines = folder / "baselines"
        self.reports.mkdir()
        self.baselines.mkdir()
        self.junit = self.reports / "smoke.xml"
        self.scores = self.reports / "metrics-smoke.json"
        self.baseline = self.baselines / "yolo26n_smoke.json"
        self.write_tests(PASSING)
        self.scores.write_text(json.dumps(SCORES))
        self.baseline.write_text(json.dumps(SCORES))

    def write_tests(self, cases):
        self.junit.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")

    def write_metrics(self, **metrics):
        scores = {**SCORES, "metrics": {**SCORES["metrics"], **metrics}}
        self.scores.write_text(json.dumps(scores))

    def report(self, suite="smoke", exit_code=0, partial=False):
        return build_quality_report(
            suite, exit_code, self.reports, self.baselines, THRESHOLDS, partial
        )


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)


def assert_failed(report, message):
    assert report["gate"]["result"] == "FAILED"
    assert any(message in problem for problem in report["gate"]["problems"]), report["gate"]


def test_report_of_a_good_run(run):
    report = run.report()

    assert report["gate"] == {"result": "PASSED", "problems": []}
    assert report["tests"]["passed"] == 1
    assert report["thresholds"] == THRESHOLDS
    evaluation = report["evaluations"][0]
    assert evaluation["dataset_fingerprint"] == "abc"
    assert evaluation["model"] == evaluation["baseline"]["model"] == SCORES["model"]
    assert evaluation["metrics"] == SCORES["metrics"]
    assert evaluation["baseline"]["metrics"] == SCORES["metrics"]
    assert evaluation["gate"]["result"] == "PASSED"
    assert evaluation["critical_classes"]["person"] == {
        "support": 26, "recall": 0.8, "baseline_recall": 0.8, "status": "PASSED",
    }


def test_regression_fails(run):
    run.write_metrics(map50=0.45)

    assert_failed(run.report(), "smoke: map50: 0.4500 is 0.0500 below baseline")


@pytest.mark.parametrize("metric", ["map50", "precision"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.5, None, "0.5"])
def test_invalid_score_fails_and_is_not_written(run, metric, value):
    """Precision is not gated, but an invalid value still means a broken run."""
    run.write_metrics(**{metric: value})

    report = run.report()

    assert report["gate"]["result"] == "FAILED"
    json.dumps(report, allow_nan=False)  # raises an error if NaN is left


# Each of these leaves pytest's exit code at 0, so only the report can notice.
@pytest.mark.parametrize("damage, message", [
    pytest.param(lambda r: r.junit.unlink(), "smoke.xml is unusable", id="no_junit"),
    pytest.param(lambda r: r.junit.write_text("<testsuites>"), "smoke.xml is unusable", id="broken_junit"),
    pytest.param(lambda r: r.write_tests(""), "no test passed", id="no_tests"),
    pytest.param(lambda r: r.write_tests(SKIPPED), "no test passed", id="all_skipped"),
    pytest.param(lambda r: r.write_tests(PASSING + FAILING), "1 tests failed", id="hidden_failure"),
    pytest.param(lambda r: r.scores.unlink(), "metrics-smoke.json is missing", id="no_scores"),
    pytest.param(lambda r: r.scores.write_text("{"), "not valid JSON", id="broken_scores"),
    pytest.param(lambda r: r.scores.write_text("{}"), "incomplete", id="empty_scores"),
    pytest.param(lambda r: r.scores.write_text("[]"), "incomplete", id="wrong_type"),
    pytest.param(lambda r: r.baseline.unlink(), "yolo26n_smoke.json is missing", id="no_baseline"),
])
def test_missing_or_damaged_results_never_pass(run, damage, message):
    damage(run)

    assert_failed(run.report(exit_code=0), message)


def test_pytest_exit_code_is_respected(run):
    assert_failed(run.report(exit_code=3), "exit code 3")


def test_other_dataset_version_fails(run):
    run.scores.write_text(json.dumps({**SCORES, "dataset_version": "2.0.0"}))

    assert_failed(run.report(), "not comparable")


def test_every_dataset_of_the_suite_is_required(run):
    run.junit.rename(run.reports / "full.xml")

    report = run.report(suite="full")

    assert_failed(report, "metrics-golden.json is missing")
    assert_failed(report, "metrics-coco128.json is missing")


def test_partial_run_does_not_need_scores(run):
    run.scores.unlink()

    assert run.report(partial=True)["gate"]["result"] == "PASSED"


def write_scenarios(run, dark_recall):
    """Leave behind a complete full run, with this recall for the dark images."""
    run.junit.rename(run.reports / "full.xml")
    for name in ("smoke", "golden", "coco128"):
        scores = json.dumps({**SCORES, "dataset": name})
        (run.reports / f"metrics-{name}.json").write_text(scores)
        (run.baselines / f"yolo26n_{name}.json").write_text(scores)

    def scenarios(recall):
        return json.dumps({
            "dataset_fingerprint": "abc", "settings": {},
            "scenarios": {"dark": {"recall": recall, "false_positives": 7}},
        })

    (run.reports / "scenarios-golden.json").write_text(scenarios(dark_recall))
    (run.baselines / "yolo26n_golden_scenarios.json").write_text(scenarios(0.5))


@pytest.mark.parametrize("recall, status", [(0.5, "PASSED"), (0.4, "FAILED")])
def test_scenarios_are_part_of_the_verdict(run, recall, status):
    write_scenarios(run, recall)

    report = run.report(suite="full")

    assert report["gate"]["result"] == status
    assert report["scenarios"]["scores"]["dark"] == {
        "recall": recall, "false_positives": 7, "baseline_recall": 0.5, "status": status,
    }


def test_missing_scenarios_fail_the_full_suite(run):
    """For example because the tests were removed."""
    write_scenarios(run, 0.5)
    (run.reports / "scenarios-golden.json").unlink()

    assert_failed(run.report(suite="full"), "scenarios: scenarios-golden.json is missing")
    assert run.report(suite="full", partial=True)["scenarios"] is None


def test_smoke_does_not_need_scenarios(run):
    assert run.report()["scenarios"] is None

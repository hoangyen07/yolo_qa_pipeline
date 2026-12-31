import copy

import pytest

from src.summary import build_summary

REPORT = {
    "suite": "smoke",
    "partial": False,
    "gate": {"result": "PASSED", "problems": []},
    "tests": {"passed": 3, "failed": 0, "skipped": 1, "failed_names": []},
    "thresholds": {"max_drop": {"map50": 0.02}, "min_score": {"map50": 0.4}},
    "evaluations": [{
        "dataset": "smoke",
        "settings": {"imgsz": 640},
        "metrics": {"precision": 0.7, "map50": 0.5},
        "baseline": {
            "settings": {"imgsz": 640},
            "metrics": {"precision": 0.7, "map50": 0.5},
        },
        "critical_classes": {
            "person": {
                "support": 26, "recall": 0.8, "baseline_recall": 0.8, "status": "PASSED",
            },
            "truck": {
                "support": 0, "recall": None, "baseline_recall": None,
                "status": "NOT ENOUGH DATA",
            },
        },
    }],
}


@pytest.fixture
def report():
    return copy.deepcopy(REPORT)


def test_summary_of_a_good_run(report):
    summary = build_summary(report)

    assert "Passed: smoke suite" in summary
    assert "3 passed, 0 failed, 1 skipped" in summary
    assert "| map50 | 0.5000 | 0.5000 | +0.0000 | 0.02 | 0.4 |" in summary
    assert "| precision | 0.7000 | 0.7000 | +0.0000 | not gated |  |" in summary
    assert "| person | 26 | 0.8000 | 0.8000 | PASSED |" in summary
    assert "| truck | 0 | none | none | NOT ENOUGH DATA |" in summary
    assert "❌" not in summary
    assert "Settings differ" not in summary


def test_summary_of_a_failed_run(report):
    report["gate"] = {"result": "FAILED", "problems": ["smoke: map50 dropped"]}
    report["evaluations"][0]["settings"]["imgsz"] = 160
    report["evaluations"][0]["metrics"]["map50"] = 0.3

    summary = build_summary(report)

    assert "Failed: smoke suite" in summary
    assert "- ❌ smoke: map50 dropped" in summary
    assert "`imgsz` is 160, the baseline used 640" in summary
    assert "| map50 | 0.5000 | 0.3000 | -0.2000 |" in summary


def test_failed_tests_are_listed_up_to_a_limit(report):
    report["tests"]["failed_names"] = [f"tests::test_{i}" for i in range(25)]

    summary = build_summary(report)

    assert "tests::test_19\n... and 5 more" in summary
    assert "tests::test_20" not in summary


def test_missing_results_are_shown_without_a_table(report):
    report["tests"] = None
    report["evaluations"] = [{"dataset": "smoke"}]

    assert "| Metric |" not in build_summary(report)


def test_partial_run_is_marked(report):
    assert "Only some tests" not in build_summary(report)

    report["partial"] = True
    assert "Only some tests" in build_summary(report)


def test_invalid_score_is_shown_as_none(report):
    report["evaluations"][0]["metrics"]["map50"] = None

    assert "| map50 | 0.5000 | none |  |" in build_summary(report)


def test_scenarios_are_listed(report):
    report["scenarios"] = {"scores": {
        "dark": {
            "images": 6, "objects": 58, "false_positives": 7, "recall": 0.3,
            "baseline_recall": 0.4, "status": "FAILED",
        },
        "background": {
            "images": 2, "objects": 0, "false_positives": 0, "recall": None,
            "baseline_recall": None, "status": "PASSED",
        },
    }}

    summary = build_summary(report)

    assert "| dark | 6 | 58 | 0.4000 | 0.3000 | 7 | FAILED |" in summary
    assert "| background | 2 | 0 | none | none | 0 | PASSED |" in summary


def test_unusable_scenarios_do_not_break_the_summary(report):
    report["scenarios"] = {"gate": {"result": "FAILED", "problems": ["missing"]}}

    assert "Critical scenarios" not in build_summary(report)

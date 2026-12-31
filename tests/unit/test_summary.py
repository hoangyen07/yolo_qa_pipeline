import pytest

from src.summary import build_summary, read_test_results

THRESHOLDS = {
    "max_drop": {"map50": 0.02},
    "min_score": {"map50": 0.4},
    "critical_classes": {
        "min_support": 20,
        "max_drop": {"recall": 0.05},
        "min_recall": {"person": 0.6, "truck": 0.1},
    },
}
TESTS = ({"passed": 3, "failed": 0, "skipped": 0}, [])


def make_report(map50=0.5, recall=0.8, imgsz=640, version="1.0.0"):
    return {
        "dataset": "smoke",
        "dataset_version": version,
        "settings": {"imgsz": imgsz},
        "metrics": {"precision": 0.7, "map50": map50},
        "classes": {"person": {"support": 26, "recall": recall}},
    }


def summarize(report, passed=True, tests=TESTS):
    return build_summary("smoke", passed, tests, [(report, make_report())], THRESHOLDS)


def test_junit_results_are_counted(tmp_path):
    path = tmp_path / "smoke.xml"
    path.write_text(
        "<testsuites><testsuite>"
        '<testcase classname="a" name="ok"/>'
        '<testcase classname="a" name="bad"><failure/></testcase>'
        '<testcase classname="a" name="broken"><error/></testcase>'
        '<testcase classname="a" name="later"><skipped/></testcase>'
        "</testsuite></testsuites>"
    )

    assert read_test_results(path) == (
        {"passed": 1, "failed": 2, "skipped": 1}, ["a::bad", "a::broken"]
    )


def test_summary_of_a_good_run():
    summary = summarize(make_report())

    assert "Passed: smoke suite" in summary
    assert "| map50 | 0.5000 | 0.5000 | +0.0000 | 0.02 | 0.4 |" in summary
    assert "| precision | 0.7000 | 0.7000 | +0.0000 | not gated |  |" in summary
    assert "| person | 26 | 0.8000 | 0.8000 | PASSED |" in summary
    assert "| truck | 0 | none | none | NOT ENOUGH DATA |" in summary
    assert "❌" not in summary
    assert "Settings differ" not in summary


def test_summary_of_a_worse_model():
    summary = summarize(make_report(map50=0.3, recall=0.5, imgsz=160), passed=False)

    assert "Failed: smoke suite" in summary
    assert "`imgsz` is 160, the baseline used 640" in summary
    assert "| map50 | 0.5000 | 0.3000 | -0.2000 |" in summary
    assert "- ❌ map50: 0.3000 is 0.2000 below baseline" in summary
    assert "- ❌ person recall:" in summary


def test_failed_tests_are_listed_up_to_a_limit():
    names = [f"tests::test_{i}" for i in range(25)]
    counts = {"passed": 0, "failed": 25, "skipped": 0}

    summary = summarize(make_report(), passed=False, tests=(counts, names))

    assert "tests::test_19\n... and 5 more" in summary
    assert "tests::test_20" not in summary


def test_scores_that_cannot_be_compared_are_explained():
    summary = summarize(make_report(version="2.0.0"), passed=False)

    assert "Not compared: smoke changed from version 1.0.0 to 2.0.0" in summary


@pytest.mark.parametrize("passed", [True, False])
def test_run_without_any_results(passed):
    summary = build_summary("smoke", passed, None, [], THRESHOLDS)

    assert "did not produce a report" in summary
    assert "No accuracy scores" in summary

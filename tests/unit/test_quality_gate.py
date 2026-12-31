import pytest

from src.quality_gate import check_quality, find_regressions, load_json, save_baseline

BASELINE = {"map50": 0.5}
MAX_DROP = {"map50": 0.02}


@pytest.mark.parametrize("score", [
    pytest.param(0.5, id="unchanged"),
    pytest.param(0.6, id="improved"),
    pytest.param(0.49, id="small_drop"),
    pytest.param(0.48, id="drop_equals_limit"),
])
def test_acceptable_score_passes(score):
    assert find_regressions({"map50": score}, BASELINE, MAX_DROP) == []


@pytest.mark.parametrize("current, message", [
    pytest.param({"map50": 0.479}, "below baseline", id="just_over_limit"),
    pytest.param({"map50": 0.0}, "below baseline", id="zero"),
    pytest.param({"map50": float("nan")}, "invalid score", id="nan"),
    pytest.param({"map50": 1.5}, "invalid score", id="above_one"),
    pytest.param({}, "missing", id="missing_metric"),
])
def test_bad_score_fails(current, message):
    failures = find_regressions(current, BASELINE, MAX_DROP)

    assert len(failures) == 1
    assert failures[0].startswith("map50:")
    assert message in failures[0]


def test_every_failed_metric_is_reported():
    failures = find_regressions(
        current={"map50": 0.1, "map50_95": 0.1, "recall": 0.5},
        baseline={"map50": 0.5, "map50_95": 0.4, "recall": 0.5},
        max_drop={"map50": 0.02, "map50_95": 0.02, "recall": 0.02},
    )

    assert [failure.split(":")[0] for failure in failures] == ["map50", "map50_95"]


def test_metric_without_a_limit_is_ignored():
    current = {"map50": 0.5, "precision": 0.1}
    baseline = {"map50": 0.5, "precision": 0.9}

    assert find_regressions(current, baseline, MAX_DROP) == []


@pytest.mark.parametrize("baseline, max_drop, message", [
    pytest.param(BASELINE, {}, "No metrics", id="nothing_to_check"),
    pytest.param(BASELINE, {"map50": -0.01}, "non-negative", id="negative_limit"),
    pytest.param(BASELINE, {"map50": float("nan")}, "non-negative", id="nan_limit"),
    pytest.param({}, MAX_DROP, "baseline must be", id="metric_not_in_baseline"),
    pytest.param({"map50": float("nan")}, MAX_DROP, "baseline must be", id="nan_baseline"),
])
def test_unusable_configuration_raises_error(baseline, max_drop, message):
    with pytest.raises(ValueError, match=message):
        find_regressions({"map50": 0.5}, baseline, max_drop)


def test_different_datasets_cannot_be_compared():
    report = {"dataset": "golden", "metrics": BASELINE}
    baseline = {"dataset": "coco128", "metrics": BASELINE}

    with pytest.raises(ValueError, match="Cannot compare golden with coco128"):
        check_quality(report, baseline, {"max_drop": MAX_DROP})


THRESHOLDS = {"max_drop": MAX_DROP}


def make_report(map50, precision=0.7):
    return {"dataset": "coco128", "metrics": {"map50": map50, "precision": precision}}


@pytest.fixture
def baseline_path(tmp_path):
    path = tmp_path / "baseline.json"
    save_baseline(path, make_report(0.5), THRESHOLDS)
    return path


def test_first_baseline_is_saved(tmp_path):
    path = tmp_path / "new_folder" / "baseline.json"

    assert save_baseline(path, make_report(0.5), THRESHOLDS) == []
    assert load_json(path) == make_report(0.5)


@pytest.mark.parametrize("report", [
    pytest.param(make_report(0.5), id="unchanged"),
    pytest.param(make_report(0.6), id="improved"),
    pytest.param(make_report(0.5, precision=0.1), id="ungated_metric_dropped"),
])
def test_baseline_without_a_drop_is_saved(baseline_path, report):
    assert save_baseline(baseline_path, report, THRESHOLDS) == []
    assert load_json(baseline_path) == report


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_lower_baseline_without_a_reason_is_refused(baseline_path, reason):
    """0.49 passes the gate, but saving it would let small drops add up."""
    report = make_report(0.49)
    assert find_regressions(report["metrics"], BASELINE, MAX_DROP) == []

    drops = save_baseline(baseline_path, report, THRESHOLDS, reason)

    assert len(drops) == 1
    assert load_json(baseline_path) == make_report(0.5)


def test_lower_baseline_with_a_reason_is_saved(baseline_path):
    drops = save_baseline(baseline_path, make_report(0.4), THRESHOLDS, "Faster model")

    assert drops == []
    assert load_json(baseline_path) == {**make_report(0.4), "reason": "Faster model"}


@pytest.mark.parametrize("report, message", [
    pytest.param(make_report(float("nan")), "must be in", id="nan_score"),
    pytest.param({**make_report(0.6), "dataset": "golden"}, "Cannot compare", id="other_dataset"),
])
def test_unusable_baseline_is_refused_even_with_a_reason(baseline_path, report, message):
    with pytest.raises(ValueError, match=message):
        save_baseline(baseline_path, report, THRESHOLDS, "Any reason")

    assert load_json(baseline_path) == make_report(0.5)


def test_different_dataset_versions_cannot_be_compared():
    report = {**make_report(0.5), "dataset_version": "1.1.0"}
    baseline = {**make_report(0.5), "dataset_version": "1.0.0"}

    with pytest.raises(ValueError, match="from version 1.0.0 to 1.1.0"):
        check_quality(report, baseline, THRESHOLDS)


def test_different_files_under_the_same_version_cannot_be_compared():
    report = {**make_report(0.5), "dataset_version": "1.0.0", "dataset_fingerprint": "b"}
    baseline = {**report, "dataset_fingerprint": "a"}

    with pytest.raises(ValueError, match="different files"):
        check_quality(report, baseline, THRESHOLDS)


def test_baseline_for_a_new_dataset_version_needs_a_reason(baseline_path):
    report = {**make_report(0.9), "dataset_version": "1.1.0"}

    problems = save_baseline(baseline_path, report, THRESHOLDS)
    assert len(problems) == 1
    assert "not comparable" in problems[0]
    assert load_json(baseline_path) == make_report(0.5)

    assert save_baseline(baseline_path, report, THRESHOLDS, "Fixed labels") == []
    assert load_json(baseline_path) == {**report, "reason": "Fixed labels"}


@pytest.mark.parametrize("score, passes", [(0.45, True), (0.449, False)])
def test_minimum_score_applies_even_without_a_regression(score, passes):
    """The baseline may have dropped too, so comparing with it is not enough."""
    thresholds = {**THRESHOLDS, "min_score": {"map50": 0.45}}

    failures = check_quality(make_report(score), make_report(score), thresholds)

    assert (failures == []) is passes

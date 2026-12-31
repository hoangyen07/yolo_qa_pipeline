from types import SimpleNamespace

import numpy as np
import pytest

from src.class_metrics import extract_class_metrics
from src.quality_gate import (
    ClassStatus,
    check_quality,
    evaluate_class_quality,
    load_json,
    save_baseline,
)

CONFIG = {
    "min_support": 20,
    "max_drop": {"recall": 0.05},
    "min_recall": {"person": 0.6},
}


def person(recall=0.8, support=20):
    return {"person": {"support": support, "recall": recall}}


# --- extract_class_metrics ---


def test_scores_are_mapped_when_class_ids_have_gaps():
    """Classes 1 and 3 have no labels, so scores and class IDs do not line up."""
    results = SimpleNamespace(
        names={0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane"},
        nt_per_class=np.array([50, 0, 30, 0, 10]),
        box=SimpleNamespace(
            ap_class_index=np.array([0, 2, 4]),
            p=np.array([0.91, 0.92, 0.93]),
            r=np.array([0.81, 0.82, 0.83]),
            ap50=np.array([0.71, 0.72, 0.73]),
            ap=np.array([0.61, 0.62, 0.63]),
        ),
    )

    assert extract_class_metrics(results) == {
        "person": {"support": 50, "precision": 0.91, "recall": 0.81, "ap50": 0.71, "ap50_95": 0.61},
        "car": {"support": 30, "precision": 0.92, "recall": 0.82, "ap50": 0.72, "ap50_95": 0.62},
        "airplane": {"support": 10, "precision": 0.93, "recall": 0.83, "ap50": 0.73, "ap50_95": 0.63},
    }


# --- evaluate_class_quality ---


@pytest.mark.parametrize("current, baseline, expected", [
    pytest.param(0.80, 0.80, ClassStatus.PASSED, id="unchanged"),
    pytest.param(0.75, 0.80, ClassStatus.PASSED, id="drop_equals_limit"),
    pytest.param(0.749, 0.80, ClassStatus.FAILED, id="drop_over_limit"),
    pytest.param(0.60, 0.60, ClassStatus.PASSED, id="equals_minimum"),
    pytest.param(0.599, 0.60, ClassStatus.FAILED, id="below_minimum"),
])
def test_acceptance_and_regression_boundaries(current, baseline, expected):
    results = evaluate_class_quality(person(current), person(baseline), CONFIG)

    assert results["person"].status is expected


@pytest.mark.parametrize("support, expected", [
    pytest.param(20, ClassStatus.FAILED, id="enough"),
    pytest.param(19, ClassStatus.NOT_ENOUGH_DATA, id="one_too_few"),
])
def test_class_is_only_judged_with_enough_objects(support, expected):
    """Recall 0 is bad, but proves little with too few objects."""
    results = evaluate_class_quality(person(0.0, support), person(), CONFIG)

    assert results["person"].status is expected


def test_class_without_labels_is_not_judged():
    results = evaluate_class_quality({}, {}, CONFIG)

    assert results["person"].status is ClassStatus.NOT_ENOUGH_DATA


def test_class_missing_from_the_results_fails():
    results = evaluate_class_quality({}, person(), CONFIG)

    assert results["person"].status is ClassStatus.FAILED
    assert "missing" in results["person"].problems[0]


def test_class_missing_from_the_baseline_raises_error():
    with pytest.raises(ValueError, match="person: no baseline"):
        evaluate_class_quality(person(), {}, CONFIG)


@pytest.mark.parametrize("recall", [float("nan"), float("inf"), float("-inf"), 1.1, -0.1])
def test_invalid_score_fails(recall):
    results = evaluate_class_quality(person(recall), person(), CONFIG)

    assert results["person"].status is ClassStatus.FAILED
    assert "invalid" in results["person"].problems[0]


@pytest.mark.parametrize("recall", [float("nan"), float("inf"), 1.1])
def test_invalid_baseline_raises_error(recall):
    with pytest.raises(ValueError, match="baseline must be"):
        evaluate_class_quality(person(), person(recall), CONFIG)


@pytest.mark.parametrize("change, message", [
    pytest.param({"min_recall": {}}, "No critical classes", id="nothing_to_check"),
    pytest.param({"min_recall": {"person": 60}}, "min recall", id="percent_not_fraction"),
    pytest.param({"min_support": 0}, "min_support", id="zero_support"),
])
def test_unusable_configuration_raises_error(change, message):
    with pytest.raises(ValueError, match=message):
        evaluate_class_quality(person(), person(), {**CONFIG, **change})


# --- use in the quality gate ---

THRESHOLDS = {"max_drop": {"map50": 0.02}, "critical_classes": CONFIG}


def make_report(classes):
    return {"dataset": "golden", "metrics": {"map50": 0.5}, "classes": classes}


def test_gate_fails_on_a_critical_class_when_map_is_unchanged():
    failures = check_quality(make_report(person(0.7)), make_report(person()), THRESHOLDS)

    assert len(failures) == 1
    assert failures[0].startswith("person recall:")


def test_lower_critical_class_needs_a_reason_to_become_the_baseline(tmp_path):
    path = tmp_path / "baseline.json"
    save_baseline(path, make_report(person(0.8)), THRESHOLDS)

    assert len(save_baseline(path, make_report(person(0.79)), THRESHOLDS)) == 1
    assert load_json(path) == make_report(person(0.8))

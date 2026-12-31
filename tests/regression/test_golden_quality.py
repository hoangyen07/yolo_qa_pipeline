"""Check the critical classes on the golden set, where the labels are reviewed."""
from collections import Counter

import pytest

from src.dataset import load_manifest
from src.labels import parse_labels
from src.paths import GOLDEN_DIR
from src.quality_gate import ClassStatus, evaluate_class_quality

pytestmark = [
    pytest.mark.regression,
    # Reuses the session fixtures, so golden is not evaluated again
    pytest.mark.parametrize("dataset", ["golden"], indirect=True),
]


@pytest.fixture
def config(thresholds):
    return thresholds["critical_classes"]


def test_critical_classes_exist_in_the_model(dataset, config, model):
    """A misspelled name would otherwise be reported as not enough data."""
    assert set(config["min_recall"]) <= set(model.names.values())


def test_baseline_matches_the_dataset_version(baseline):
    assert baseline["dataset_version"] == load_manifest(GOLDEN_DIR)["version"]


def test_object_counts_match_the_label_files(report, model):
    """Counted without Ultralytics, so a wrong class mapping would show up."""
    expected = Counter(
        model.names[annotation.class_id]
        for path in (GOLDEN_DIR / "labels").glob("*.txt")
        for annotation in parse_labels(path.read_text())
    )

    actual = {name: scores["support"] for name, scores in report["classes"].items()}
    assert actual == expected


def test_no_critical_class_fails(report, baseline, config):
    results = evaluate_class_quality(report["classes"], baseline["classes"], config)

    failed = {n: r.problems for n, r in results.items() if r.status is ClassStatus.FAILED}
    assert failed == {}
    assert ClassStatus.PASSED in {r.status for r in results.values()}


def test_degraded_model_fails_every_judged_class(degraded_report, baseline, config):
    results = evaluate_class_quality(
        degraded_report["classes"], baseline["classes"], config
    )

    assert ClassStatus.PASSED not in {r.status for r in results.values()}
    assert results["person"].status is ClassStatus.FAILED

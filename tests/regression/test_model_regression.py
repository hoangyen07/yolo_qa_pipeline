"""Compare the model's scores on each dataset with that dataset's baseline."""
import pytest

from src.quality_gate import check_quality

pytestmark = pytest.mark.regression


def test_model_has_not_regressed(report, baseline, thresholds):
    assert check_quality(report, baseline, thresholds) == []


def test_baseline_uses_the_same_settings(report, baseline):
    """A changed setting needs a new baseline, even if the scores still pass."""
    assert report["settings"] == baseline["settings"]


def test_gate_detects_a_degraded_model(degraded_report, baseline, thresholds):
    """The gate is only useful if a worse model actually fails it."""
    failures = check_quality(degraded_report, baseline, thresholds)

    for metric in thresholds["max_drop"]:
        assert any(failure.startswith(f"{metric}:") for failure in failures)

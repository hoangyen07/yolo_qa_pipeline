"""Behaviour under constant load for the configured time."""
import pytest

from src.benchmark import find_limit_violations

pytestmark = [pytest.mark.nightly, pytest.mark.stress]


@pytest.fixture
def config(performance_config):
    return performance_config["stress"]


def check(report, config, metric):
    return find_limit_violations(report["results"], {metric: config["limits"][metric]})


def test_load_lasts_for_the_configured_time(stress_report, config):
    assert stress_report["measured_s"] >= config["duration_s"] * 0.95


def test_every_call_returns_the_same_detections(stress_report):
    """The input never changes, so the output must not change under load."""
    assert len(stress_report["detections_per_call"]) == 1
    assert stress_report["detections_per_call"][0] > 0


def test_p95_latency_is_within_the_limit(stress_report, config):
    assert check(stress_report, config, "p95_ms") == []


def test_latency_does_not_drift(stress_report, config):
    assert check(stress_report, config, "p50_drift_percent") == []


def test_peak_memory_is_within_the_limit(stress_report, config):
    assert check(stress_report, config, "rss_peak_mb") == []


def test_memory_does_not_grow(stress_report, config):
    assert check(stress_report, config, "rss_growth_mb") == []

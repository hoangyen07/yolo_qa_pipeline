"""Latency and FPS of single-image inference, after warm-up."""
import time

import pytest

from src.benchmark import find_limit_violations, measure_iterations, summarize_latencies
from src.inference import predict
from src.paths import SAMPLE_IMAGE

pytestmark = [pytest.mark.nightly, pytest.mark.perf]


@pytest.fixture
def config(performance_config):
    return performance_config["benchmark"]


def check(report, config, metric):
    return find_limit_violations(report["results"], {metric: config["limits"][metric]})


def test_only_measured_iterations_are_counted(benchmark_report, config):
    assert config["warmup_iterations"] > 0
    assert benchmark_report["results"]["iterations"] == config["iterations"]


def test_percentiles_are_ordered(benchmark_report):
    results = benchmark_report["results"]

    assert 0 < results["p50_ms"] <= results["p95_ms"] <= results["p99_ms"] <= results["max_ms"]


def test_p95_latency_is_within_the_limit(benchmark_report, config):
    assert check(benchmark_report, config, "p95_ms") == []


def test_fps_is_within_the_limit(benchmark_report, config):
    assert check(benchmark_report, config, "fps") == []


def test_gate_detects_a_slow_model(model, config):
    """Add a delay as long as the p95 limit, so every call must break it."""
    delay_s = config["limits"]["p95_ms"]["max"] / 1000

    def slow_inference():
        time.sleep(delay_s)
        predict(model, str(SAMPLE_IMAGE))

    results = summarize_latencies(measure_iterations(slow_inference, 10))
    violations = find_limit_violations(results, config["limits"])

    assert any(v.startswith("p95_ms:") and "above" in v for v in violations)
    assert any(v.startswith("fps:") and "below" in v for v in violations)

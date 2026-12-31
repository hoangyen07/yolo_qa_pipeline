"""CPU and memory use of single-image inference."""
import time

import psutil
import pytest

from src.benchmark import find_limit_violations
from src.resource_monitor import MEGABYTE, ResourceMonitor

pytestmark = [pytest.mark.nightly, pytest.mark.perf]


@pytest.fixture
def config(performance_config):
    return performance_config["benchmark"]


def check(results, config, metric):
    return find_limit_violations(results, {metric: config["limits"][metric]})


def test_samples_cover_the_whole_run(benchmark_report, config):
    expected = benchmark_report["measured_s"] / config["sample_interval_s"]

    assert benchmark_report["results"]["samples"] >= expected * 0.5


def test_cpu_use_is_possible_for_this_machine(benchmark_report):
    results = benchmark_report["results"]

    assert 0 < results["cpu_mean_percent"] <= results["cpu_max_percent"]
    assert results["cpu_max_percent"] <= 100 * psutil.cpu_count() * 1.1  # timer error


def test_peak_memory_is_within_the_limit(benchmark_report, config):
    assert check(benchmark_report["results"], config, "rss_peak_mb") == []


def test_memory_does_not_grow(benchmark_report, config):
    assert check(benchmark_report["results"], config, "rss_growth_mb") == []


def test_idle_process_uses_less_cpu_than_inference(benchmark_report):
    """Shows that the monitor measures the work and not a constant."""
    with ResourceMonitor() as monitor:
        time.sleep(0.5)

    idle = monitor.summary()["cpu_mean_percent"]
    assert idle < benchmark_report["results"]["cpu_mean_percent"] / 2


def test_gate_detects_a_memory_leak(config):
    """Keep twice the allowed memory, in steps, and never release it."""
    steps = 20
    size = 2 * config["limits"]["rss_growth_mb"]["max"] * MEGABYTE // steps
    leaked = []

    with ResourceMonitor(interval_s=0.02) as monitor:
        for _ in range(steps):
            leaked.append(bytearray(b"x") * size)  # written to, so really in RAM
            time.sleep(0.03)

    violations = check(monitor.summary(), config, "rss_growth_mb")
    assert len(violations) == 1
    assert "above" in violations[0]

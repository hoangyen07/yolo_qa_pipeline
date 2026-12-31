import threading
import time
from types import SimpleNamespace

import pytest

from src.resource_monitor import MEGABYTE, ResourceMonitor, ResourceSample


class FakeProcess:
    def cpu_percent(self):
        return 150.0

    def memory_info(self):
        return SimpleNamespace(rss=300 * MEGABYTE)


def make_monitor(rss_values, cpu_values=None):
    monitor = ResourceMonitor(process=FakeProcess())
    cpu_values = cpu_values or [100.0] * len(rss_values)
    monitor.samples = [
        ResourceSample(cpu, rss) for cpu, rss in zip(cpu_values, rss_values, strict=True)
    ]
    return monitor


def test_samples_are_taken_in_the_background():
    with ResourceMonitor(interval_s=0.005, process=FakeProcess()) as monitor:
        time.sleep(0.1)

    assert len(monitor.samples) >= 2
    assert set(monitor.samples) == {ResourceSample(cpu_percent=150.0, rss_mb=300.0)}


def test_thread_stops_even_when_the_code_fails():
    before = threading.active_count()

    with pytest.raises(RuntimeError, match="inference failed"):
        with ResourceMonitor(interval_s=0.005, process=FakeProcess()):
            raise RuntimeError("inference failed")

    assert threading.active_count() == before


def test_summary_of_cpu_and_peak_memory():
    summary = make_monitor([300, 500, 310, 310], [100, 200, 300, 200]).summary()

    assert summary["cpu_mean_percent"] == 200
    assert summary["cpu_max_percent"] == 300
    assert summary["rss_peak_mb"] == 500


@pytest.mark.parametrize("rss, growth", [
    pytest.param([300] * 12, 0, id="steady"),
    pytest.param([300] * 3 + [350] * 6 + [400] * 3, 100, id="leak"),
    pytest.param([300] * 10 + [900] + [300], 0, id="short_peak"),
    pytest.param([400] * 3 + [300] * 9, -100, id="released"),
])
def test_memory_growth(rss, growth):
    assert make_monitor(rss).summary()["rss_growth_mb"] == growth


def test_run_without_samples_raises_error():
    with pytest.raises(ValueError, match="No samples"):
        make_monitor([]).summary()


@pytest.mark.parametrize("interval", [0, -1])
def test_invalid_interval_raises_error(interval):
    with pytest.raises(ValueError, match="must be positive"):
        ResourceMonitor(interval_s=interval)

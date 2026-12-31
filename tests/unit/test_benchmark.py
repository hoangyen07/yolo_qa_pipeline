import pytest

from src.benchmark import (
    find_limit_violations,
    measure_for,
    measure_iterations,
    summarize_latencies,
    warm_up,
)


class FakeClock:
    """A clock that only moves when told to, so tests are exact and instant."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


def test_warm_up_calls_are_not_measured(clock):
    durations = iter([0.9, 0.8, 0.02, 0.03])  # two slow first calls

    def work():
        clock.now += next(durations)

    warm_up(work, 2)

    assert measure_iterations(work, 2, clock) == pytest.approx([20, 30])


def test_measuring_stops_when_the_time_is_up(clock):
    def work():
        clock.now += 0.25

    assert measure_for(work, 1.0, clock) == pytest.approx([250] * 4)


@pytest.mark.parametrize("measure", [measure_iterations, measure_for])
@pytest.mark.parametrize("amount", [0, -1])
def test_nothing_to_measure_raises_error(measure, amount):
    with pytest.raises(ValueError, match="must be positive"):
        measure(lambda: None, amount)


def test_percentiles_and_fps():
    """For 1 to 101 ms, percentile p is exactly p + 1."""
    summary = summarize_latencies([float(ms) for ms in range(101, 0, -1)])

    assert summary["iterations"] == 101
    assert (summary["p50_ms"], summary["p95_ms"], summary["p99_ms"]) == (51, 96, 100)
    assert summary["max_ms"] == 101
    assert summary["fps"] == pytest.approx(1000 / 51, abs=0.001)


def test_fps_includes_slow_calls():
    """The median is 10 ms, but 4 calls took 100 ms in total."""
    assert summarize_latencies([10.0, 10.0, 10.0, 70.0])["fps"] == 40


@pytest.mark.parametrize("latencies, drift", [
    pytest.param([10.0] * 8, 0, id="steady"),
    pytest.param([10.0] * 6 + [15.0] * 2, 50, id="slower"),
    pytest.param([10.0] * 2 + [5.0] * 6, -50, id="faster"),
    pytest.param([10.0], 0, id="single_call"),
])
def test_drift_compares_the_end_with_the_start(latencies, drift):
    assert summarize_latencies(latencies)["p50_drift_percent"] == pytest.approx(drift)


@pytest.mark.parametrize("latencies", [[], [10.0, float("nan")], [float("inf")], [0.0], [-1.0]])
def test_unusable_latencies_raise_error(latencies):
    with pytest.raises(ValueError):
        summarize_latencies(latencies)


@pytest.mark.parametrize("value, limit, message", [
    pytest.param(50.0, {"max": 50}, None, id="equals_max"),
    pytest.param(50.1, {"max": 50}, "above 50", id="over_max"),
    pytest.param(20.0, {"min": 20}, None, id="equals_min"),
    pytest.param(19.9, {"min": 20}, "below 20", id="under_min"),
    pytest.param(float("nan"), {"max": 50}, "invalid", id="nan"),
])
def test_limits(value, limit, message):
    violations = find_limit_violations({"x": value}, {"x": limit})

    if message is None:
        assert violations == []
    else:
        assert len(violations) == 1
        assert message in violations[0]


def test_missing_result_is_a_violation():
    assert len(find_limit_violations({}, {"p95_ms": {"max": 50}})) == 1


@pytest.mark.parametrize("limits", [{}, {"x": {}}, {"x": {"maximum": 5}}])
def test_unusable_limits_raise_error(limits):
    with pytest.raises(ValueError):
        find_limit_violations({"x": 1.0}, limits)

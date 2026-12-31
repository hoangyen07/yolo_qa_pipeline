"""Measure how long a function takes and check the result against limits."""
import math
import time
from collections.abc import Callable, Sequence
from statistics import median

import numpy as np


def warm_up(func: Callable[[], object], iterations: int) -> None:
    """Run without measuring. The first calls are slower and would skew results."""
    for _ in range(iterations):
        func()


def measure_iterations(
    func: Callable[[], object],
    iterations: int,
    clock: Callable[[], float] = time.perf_counter,
) -> list[float]:
    """Return the duration of each call in milliseconds."""
    if iterations < 1:
        raise ValueError(f"Iterations must be positive, got {iterations}")
    return [_time_call(func, clock) for _ in range(iterations)]


def measure_for(
    func: Callable[[], object],
    seconds: float,
    clock: Callable[[], float] = time.perf_counter,
) -> list[float]:
    """Repeat calls until the time is up and return each duration in milliseconds."""
    if not seconds > 0:
        raise ValueError(f"Duration must be positive, got {seconds}")

    latencies = []
    end = clock() + seconds
    while clock() < end:
        latencies.append(_time_call(func, clock))
    return latencies


def _time_call(func: Callable[[], object], clock: Callable[[], float]) -> float:
    start = clock()
    func()
    return (clock() - start) * 1000


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    """
    Calculate latency percentiles, FPS and drift.

    p95 is the time that 95% of the calls stay within. Drift compares the median
    of the last quarter with the first: positive means calls became slower.

    Raises:
        ValueError: If there are no latencies, or one is not a positive number.
    """
    if not latencies_ms:
        raise ValueError("No latencies to summarize")
    if not all(math.isfinite(value) and value > 0 for value in latencies_ms):
        raise ValueError("Latencies must be positive, finite numbers")

    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    quarter = max(1, len(latencies_ms) // 4)
    first, last = median(latencies_ms[:quarter]), median(latencies_ms[-quarter:])
    return {
        "iterations": len(latencies_ms),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "p99_ms": round(float(p99), 3),
        "max_ms": round(max(latencies_ms), 3),
        "fps": round(1000 * len(latencies_ms) / sum(latencies_ms), 3),
        "p50_drift_percent": round(100 * (last / first - 1), 3),
    }


def find_limit_violations(
    results: dict[str, float], limits: dict[str, dict[str, float]]
) -> list[str]:
    """
    List results outside their limits. A result equal to a limit passes.

    Args:
        results: Measured values.
        limits: For each metric, a "min", a "max" or both.

    Raises:
        ValueError: If there are no limits, or one has neither min nor max.
    """
    if not limits:
        raise ValueError("No limits to check")

    violations = []
    for name, limit in limits.items():
        if not limit or not set(limit) <= {"min", "max"}:
            raise ValueError(f"{name}: limit needs min or max, got {limit}")

        value = results.get(name, math.nan)
        if not math.isfinite(value):
            violations.append(f"{name}: missing or invalid result ({value})")
        elif value > limit.get("max", math.inf):
            violations.append(f"{name}: {value:.2f} is above {limit['max']}")
        elif value < limit.get("min", -math.inf):
            violations.append(f"{name}: {value:.2f} is below {limit['min']}")
    return violations

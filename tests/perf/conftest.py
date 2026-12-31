"""Performance tests run one at a time and only when asked for.

pytest -m perf
pytest -m stress
"""
import logging
import os

import pytest

from scripts.benchmark_model import run_benchmark
from src.paths import PERFORMANCE_PATH
from src.quality_gate import load_json

logger = logging.getLogger(__name__)


def pytest_collection_modifyitems(config, items):
    """Skip these tests unless -m names them, so a normal run stays fast."""
    expression = config.option.markexpr
    for item in items:
        for marker in ("perf", "stress"):
            if item.get_closest_marker(marker) and marker not in expression:
                item.add_marker(pytest.mark.skip(reason=f"run with: pytest -m {marker}"))


@pytest.fixture(scope="session", autouse=True)
def run_sequentially():
    """Parallel tests would compete for the CPU and distort the results."""
    if "PYTEST_XDIST_WORKER" in os.environ:
        pytest.fail("Performance tests must not run in parallel")


@pytest.fixture(scope="session")
def performance_config():
    return load_json(PERFORMANCE_PATH)


@pytest.fixture(scope="session")
def benchmark_report(model, performance_config):
    report = run_benchmark(model, performance_config["benchmark"])
    logger.info("Benchmark: %s", report)
    return report


@pytest.fixture(scope="session")
def stress_report(model, performance_config):
    report = run_benchmark(model, performance_config["stress"])
    logger.info("Stress: %s", report)
    return report

import logging

import pytest

from scripts.evaluate_model import BASELINE_PATH, THRESHOLDS_PATH, evaluate
from src.quality_gate import load_json

logger = logging.getLogger(__name__)


@pytest.fixture(scope="session")
def baseline():
    return load_json(BASELINE_PATH)


@pytest.fixture(scope="session")
def thresholds():
    return load_json(THRESHOLDS_PATH)


@pytest.fixture(scope="session")
def report(tmp_path_factory):
    """Scores of the current model with the default settings."""
    result = evaluate(output_dir=tmp_path_factory.mktemp("evaluation"))
    logger.info("Default settings: %s", result["metrics"])
    return result


@pytest.fixture(scope="session")
def degraded_report(tmp_path_factory):
    """Scores made worse on purpose with a much smaller input size."""
    result = evaluate(imgsz=160, output_dir=tmp_path_factory.mktemp("degraded"))
    logger.info("imgsz=160: %s", result["metrics"])
    return result

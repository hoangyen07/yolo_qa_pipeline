import logging
import os
from pathlib import Path

import pytest

from scripts.evaluate_model import (
    DATASETS,
    baseline_path,
    evaluate,
)
from src.paths import GOLDEN_DIR, THRESHOLDS_PATH
from src.quality_gate import load_json, save_json

logger = logging.getLogger(__name__)


@pytest.fixture(scope="session", params=[
    pytest.param(name, marks=pytest.mark.smoke if name == "smoke" else ())
    for name in DATASETS
])
def dataset(request):
    """Run every regression test once per dataset. The smoke suite only runs smoke."""
    if request.param != "coco128" and not (GOLDEN_DIR / "images").exists():
        pytest.skip("golden images missing; run: python -m scripts.prepare_golden")
    return request.param


@pytest.fixture(scope="session")
def baseline(dataset):
    return load_json(baseline_path(dataset))


@pytest.fixture(scope="session")
def thresholds():
    return load_json(THRESHOLDS_PATH)


@pytest.fixture(scope="session")
def report(dataset, tmp_path_factory):
    """Scores of the current model with the default settings."""
    result = evaluate(dataset, output_dir=tmp_path_factory.mktemp("evaluation"))
    logger.info("%s, default settings: %s", dataset, result["metrics"])
    if "REPORT_DIR" in os.environ:  # set by run_tests.sh, used for summary.md
        save_json(Path(os.environ["REPORT_DIR"]) / f"metrics-{dataset}.json", result)
    return result


@pytest.fixture(scope="session")
def degraded_report(dataset, tmp_path_factory):
    """Scores made worse on purpose with a much smaller input size."""
    result = evaluate(
        dataset, imgsz=160, output_dir=tmp_path_factory.mktemp("degraded")
    )
    logger.info("%s, imgsz=160: %s", dataset, result["metrics"])
    return result

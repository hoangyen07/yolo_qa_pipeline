import logging
from functools import cache

import pytest

from scripts.evaluate_model import IMAGE_SIZE, evaluate
from src.evaluation import load_samples
from src.inference import load_project_model, predict
from src.paths import GOLDEN_DIR, MODEL_PATH, SAMPLE_IMAGE
from src.tiers import find_tier

logger = logging.getLogger(__name__)


@pytest.hookimpl(tryfirst=True)  # before -m selects the tests
def pytest_collection_modifyitems(items):
    """Give every test exactly one tier, and put the nightly tests first."""
    for item in items:
        try:
            tier = find_tier({marker.name for marker in item.iter_markers()})
        except ValueError as error:
            raise pytest.UsageError(f"{item.nodeid}: {error}") from error
        item.add_marker(tier)
    # Speed and memory are measured first: evaluations leave hundreds of MB behind,
    # which would hide a leak. The other tests keep their order.
    items.sort(key=lambda item: find_tier({m.name for m in item.iter_markers()}) != "nightly")


@pytest.fixture(scope='session')
def model():
    logger.info("Loading model: %s", MODEL_PATH)
    return load_project_model()

@pytest.fixture(scope="module")
def prediction(model):
    result = predict(model, str(SAMPLE_IMAGE))
    logger.info("%s: %d detections", SAMPLE_IMAGE, len(result[0].boxes))
    return result


@pytest.fixture(scope="session")
def evaluate_once(tmp_path_factory):
    """Evaluate a dataset, or return the report if that was already done."""

    @cache
    def run(dataset, imgsz=IMAGE_SIZE):
        report = evaluate(
            dataset, imgsz=imgsz, output_dir=tmp_path_factory.mktemp("evaluation")
        )
        logger.info("%s, imgsz=%s: %s", dataset, imgsz, report["metrics"])
        return report

    return run


@pytest.fixture(scope="session")
def golden_samples(model):
    """Predictions and labels of every golden image, shared by all tests."""
    if not (GOLDEN_DIR / "images").exists():
        pytest.skip("golden images missing; run: python -m scripts.prepare_golden")
    return load_samples(model, GOLDEN_DIR, IMAGE_SIZE)

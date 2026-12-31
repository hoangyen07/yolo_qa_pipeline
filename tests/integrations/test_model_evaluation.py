"""Score real model predictions on the golden set with the project's metrics."""
import logging

import pytest

from scripts.cross_check_metrics import score_with_ultralytics
from src.evaluation import (
    count_matches,
    load_samples,
    score_class_average,
    score_overall,
)
from src.paths import GOLDEN_DIR, MODEL_PATH

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.skipif(
    not (GOLDEN_DIR / "images").exists(),
    reason="golden images missing; run: python -m scripts.prepare_golden",
)

# Room for known differences; see docs/metric_cross_check.md
TOLERANCE = 0.05


@pytest.fixture(scope="module")
def samples(model):
    return load_samples(model, GOLDEN_DIR)


def test_every_labelled_object_is_counted(samples):
    objects = sum(len(sample.ground_truths) for sample in samples)
    counts = count_matches(samples, confidence=0.25)

    assert counts.tp > 0
    assert counts.tp + counts.fn == objects


def test_higher_confidence_trades_recall_for_precision(samples):
    low_precision, low_recall = score_overall(samples, confidence=0.25)
    high_precision, high_recall = score_overall(samples, confidence=0.5)

    assert high_precision > low_precision
    assert high_recall < low_recall


def test_class_average_agrees_with_ultralytics(samples):
    precision, recall, confidence = score_with_ultralytics(MODEL_PATH, GOLDEN_DIR)
    ours = score_class_average(samples, confidence)
    logger.info("Project: %s, Ultralytics: %s", ours, (precision, recall))

    assert ours == pytest.approx((precision, recall), abs=TOLERANCE)

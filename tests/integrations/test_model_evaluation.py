"""Score real model predictions on the golden set with the project's metrics."""
import logging

import pytest

from src.evaluation import (
    count_matches,
    score_class_average,
    score_overall,
)

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.full

# Room for known differences; see docs/metric_cross_check.md
TOLERANCE = 0.05


def test_every_labelled_object_is_counted(golden_samples):
    objects = sum(len(sample.ground_truths) for sample in golden_samples)
    counts = count_matches(golden_samples, confidence=0.25)

    assert counts.tp > 0
    assert counts.tp + counts.fn == objects


def test_higher_confidence_trades_recall_for_precision(golden_samples):
    low_precision, low_recall = score_overall(golden_samples, confidence=0.25)
    high_precision, high_recall = score_overall(golden_samples, confidence=0.5)

    assert high_precision > low_precision
    assert high_recall < low_recall


def test_class_average_agrees_with_ultralytics(golden_samples, evaluate_once):
    report = evaluate_once("golden")
    ours = score_class_average(golden_samples, report["best_confidence"])
    theirs = (report["metrics"]["precision"], report["metrics"]["recall"])
    logger.info("Project: %s, Ultralytics: %s", ours, theirs)

    assert ours == pytest.approx(theirs, abs=TOLERANCE)

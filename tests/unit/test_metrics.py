import logging

import pytest

from src.metrics import calculate_f1, calculate_precision, calculate_recall

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("tp, fp, expected", [
    pytest.param(2, 1, 2 / 3, id="mixed"),
    pytest.param(5, 0, 1.0, id="no_false_positives"),
    pytest.param(0, 3, 0.0, id="no_true_positives"),
    pytest.param(0, 0, 0.0, id="no_predictions"),
])
def test_precision_values(tp, fp, expected):
    assert calculate_precision(tp, fp) == pytest.approx(expected)


@pytest.mark.parametrize("tp, fn, expected", [
    pytest.param(3, 1, 3 / 4, id="mixed"),
    pytest.param(5, 0, 1.0, id="no_false_negatives"),
    pytest.param(0, 3, 0.0, id="no_true_positives"),
    pytest.param(0, 0, 0.0, id="no_ground_truths"),
])
def test_recall_values(tp, fn, expected):
    assert calculate_recall(tp, fn) == pytest.approx(expected)


@pytest.mark.parametrize("precision, recall, expected", [
    pytest.param(1.0, 1.0, 1.0, id="perfect"),
    pytest.param(0.5, 0.5, 0.5, id="equal_scores"),
    pytest.param(2 / 3, 1.0, 0.8, id="precision_lower"),
    pytest.param(1.0, 2 / 3, 0.8, id="recall_lower"),
    pytest.param(1.0, 0.0, 0.0, id="zero_recall"),
    pytest.param(0.0, 0.0, 0.0, id="both_zero"),
    pytest.param(0.0, 1.0, 0.0, id="zero_precision"),
])
def test_f1_values(precision, recall, expected):
    assert calculate_f1(precision, recall) == pytest.approx(expected)


@pytest.mark.parametrize("tp, fp", [
    pytest.param(-1, 1, id="negative_tp"),
    pytest.param(1, -1, id="negative_fp"),
])
def test_precision_rejects_negative_count(tp, fp):
    with pytest.raises(ValueError, match="TP and FP"):
        calculate_precision(tp, fp)


@pytest.mark.parametrize("tp, fn", [
    pytest.param(-1, 1, id="negative_tp"),
    pytest.param(1, -1, id="negative_fn"),
])
def test_recall_rejects_negative_count(tp, fn):
    with pytest.raises(ValueError, match="TP and FN"):
        calculate_recall(tp, fn)


@pytest.mark.parametrize("precision, recall", [
    pytest.param(1.2, 0.5, id="precision_above_one"),
    pytest.param(0.5, -0.1, id="negative_recall"),
    pytest.param(-0.1, 0.5, id="negative_precision"),
    pytest.param(0.5, 1.2, id="recall_above_one"),
    pytest.param(float("nan"), 0.5, id="nan"),
    pytest.param(0.5, float("nan"), id="nan_recall"),
    pytest.param(float("inf"), 0.5, id="infinite_precision"),
    pytest.param(0.5, float("inf"), id="infinite_recall"),
])
def test_f1_rejects_invalid_input(precision, recall):
    logger.info("Input: precision=%s, recall=%s", precision, recall)
    with pytest.raises(ValueError) as error:
        calculate_f1(precision, recall)

    logger.info("Raised: %s", error.value)

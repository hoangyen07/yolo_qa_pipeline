import pytest

from src.matching import (
    GroundTruth,
    Prediction,
    MatchResult,
    match_predictions,
)
from src.metrics import (
    calculate_precision,
    calculate_recall,
    calculate_f1,
)


def test_evaluation_pipeline():
    # Arrange
    ground_truths = [
        GroundTruth(bbox=(0,0,10,10), class_id=0), #G1: person
        GroundTruth(bbox=(20,0,30,10), class_id=2) #G2: car
    ]
    predictions = [
        Prediction(bbox=(0, 0, 10, 9), class_id=0, confidence=0.9), # match
        Prediction(bbox=(0, 0, 10, 8), class_id=0, confidence=0.8), # duplicate
        Prediction(bbox=(25, 0, 35, 10), class_id=2, confidence=0.7), # low IoU
    ]
    # Act
    result = match_predictions(predictions, ground_truths)
    precision = calculate_precision(result.tp, result.fp)
    recall = calculate_recall(result.tp, result.fn)
    f1 = calculate_f1(precision, recall)
    
    # Assert
    assert result == MatchResult(tp=1, fp=2, fn=1)
    assert precision == pytest.approx(1 / 3)
    assert recall == pytest.approx(1 / 2)
    assert f1 == pytest.approx(0.4)
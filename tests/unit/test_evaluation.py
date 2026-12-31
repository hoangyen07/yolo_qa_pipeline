from types import SimpleNamespace

import pytest
import torch

from src.evaluation import (
    ImageSample,
    count_matches,
    load_samples,
    score_class_average,
    score_overall,
    to_predictions,
)
from src.matching import GroundTruth, MatchResult, Prediction

BOX = (0.0, 0.0, 10.0, 10.0)
OTHER_BOX = (50.0, 50.0, 60.0, 60.0)

# Class 0 has 3 objects, all found. Class 1 has 1 object, missed.
SAMPLES = [
    ImageSample([Prediction(BOX, 0, 0.9)], [GroundTruth(BOX, 0)]),
    ImageSample([Prediction(BOX, 0, 0.8)], [GroundTruth(BOX, 0)]),
    ImageSample(
        [Prediction(BOX, 0, 0.3), Prediction(OTHER_BOX, 1, 0.6)],
        [GroundTruth(BOX, 0), GroundTruth(BOX, 1)],
    ),
]


def make_result(xyxy, cls, conf):
    return SimpleNamespace(boxes=SimpleNamespace(
        xyxy=torch.tensor(xyxy).reshape(-1, 4),
        cls=torch.tensor(cls),
        conf=torch.tensor(conf),
    ))


def test_yolo_result_is_converted():
    result = make_result([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], [0.0, 2.0], [0.5, 0.25])

    assert to_predictions(result) == [
        Prediction((1.0, 2.0, 3.0, 4.0), 0, 0.5),
        Prediction((5.0, 6.0, 7.0, 8.0), 2, 0.25),
    ]


def test_result_without_detections_is_converted():
    assert to_predictions(make_result([], [], [])) == []


@pytest.mark.parametrize("confidence, class_id, expected", [
    pytest.param(0.1, None, MatchResult(tp=3, fp=1, fn=1), id="all_classes"),
    pytest.param(0.3, 0, MatchResult(tp=3, fp=0, fn=0), id="class_0_at_threshold"),
    pytest.param(0.1, 1, MatchResult(tp=0, fp=1, fn=1), id="class_1"),
    pytest.param(0.7, None, MatchResult(tp=2, fp=0, fn=2), id="high_confidence"),
])
def test_matches_are_added_over_images(confidence, class_id, expected):
    assert count_matches(SAMPLES, confidence, class_id) == expected


def test_overall_score_weighs_every_object_the_same():
    assert score_overall(SAMPLES, 0.1) == pytest.approx((3 / 4, 3 / 4))


def test_class_average_weighs_every_class_the_same():
    assert score_class_average(SAMPLES, 0.1) == pytest.approx((1 / 2, 1 / 2))


def test_class_average_without_labels_raises_error():
    with pytest.raises(ValueError, match="No labelled objects"):
        score_class_average([ImageSample([], [])], 0.1)


def test_missing_images_raise_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No images"):
        load_samples(None, tmp_path)

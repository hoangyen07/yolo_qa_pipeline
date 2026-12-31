import copy

import pytest

from src.evaluation import ImageSample
from src.matching import GroundTruth, Prediction
from src.quality_gate import check_scenarios
from src.scenarios import SCENARIOS, LabelledImage, score_scenarios

BIG = GroundTruth((0, 0, 100, 100), 0)
CONFIG = {"max_drop": 0.05, "max_false_positives": {"background": 0}}


def make_image(labels=(BIG,), brightness=120):
    return LabelledImage(None, tuple(labels), brightness)


def boxes(count, size, step=200):
    return [GroundTruth((i * step, 0, i * step + size, size), 0) for i in range(count)]


@pytest.mark.parametrize("image, expected", [
    (make_image(), []),
    (make_image(labels=[]), ["background"]),
    (make_image(brightness=79.9), ["dark"]),
    (make_image(brightness=80), []),
    (make_image(boxes(15, 100)), ["crowded"]),
    (make_image(boxes(14, 100)), []),
    (make_image(boxes(3, 31)), ["small"]),
    (make_image(boxes(3, 32)), []),
    (make_image(boxes(2, 31)), []),
    (make_image(boxes(2, 100, step=50)), ["overlap"]),  # IoU 1/3
    (make_image(boxes(2, 100, step=60)), []),  # IoU 1/4
    (make_image(boxes(15, 31, step=10), 10), ["dark", "crowded", "small", "overlap"]),
])
def test_scenarios_of_an_image(image, expected):
    assert image.scenarios == expected


def test_scores_count_only_images_of_the_scenario():
    found = ImageSample([Prediction(BIG.bbox, 0, 0.9)], [BIG])
    missed = ImageSample([Prediction(BIG.bbox, 0, 0.2)], [BIG])  # below the confidence
    invented = ImageSample([Prediction(BIG.bbox, 0, 0.9)], [])

    scores = score_scenarios(
        [found, missed, invented], [["dark", "small"], ["dark"], ["background"]], 0.25
    )

    assert scores["dark"] == {
        "images": 2, "objects": 2, "false_positives": 0, "recall": 0.5,
    }
    assert scores["small"]["recall"] == 1
    assert scores["background"] == {
        "images": 1, "objects": 0, "false_positives": 1, "recall": None,
    }


@pytest.fixture
def report():
    scores = {"images": 5, "objects": 60, "false_positives": 9, "recall": 0.5}
    scenarios = {name: dict(scores) for name in SCENARIOS}
    scenarios["background"] = {
        "images": 2, "objects": 0, "false_positives": 0, "recall": None,
    }
    return {
        "dataset_fingerprint": "a", "settings": {"confidence": 0.25},
        "scenarios": scenarios,
    }


def test_one_bad_scenario_fails_alone(report):
    baseline = copy.deepcopy(report)
    report["scenarios"]["dark"]["recall"] = 0.449
    report["scenarios"]["small"]["recall"] = 0.45  # exactly the allowed drop

    problems = check_scenarios(report, baseline, CONFIG)

    assert [name for name, texts in problems.items() if texts] == ["dark"]


def test_detection_on_a_background_image_fails(report):
    baseline = copy.deepcopy(report)
    report["scenarios"]["background"]["false_positives"] = 1

    assert check_scenarios(report, baseline, CONFIG)["background"]


def test_scenario_without_objects_fails(report):
    baseline = copy.deepcopy(report)
    report["scenarios"]["dark"]["recall"] = None

    assert check_scenarios(report, baseline, CONFIG)["dark"]


@pytest.mark.parametrize("key", ["dataset_fingerprint", "settings"])
def test_reports_for_different_conditions_cannot_be_compared(report, key):
    baseline = {**report, key: "other"}

    with pytest.raises(ValueError, match="not comparable"):
        check_scenarios(report, baseline, CONFIG)

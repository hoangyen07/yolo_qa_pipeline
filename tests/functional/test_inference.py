"""Check that the model loads and returns usable detections."""
import pytest
from ultralytics.utils import ASSETS

from src.inference import load_model, predict


@pytest.fixture(scope="module")
def result():
    return predict(load_model(), ASSETS / "bus.jpg")


def test_detects_expected_classes(result):
    names = {result.names[int(cls)] for cls in result.boxes.cls}
    assert {"person", "bus"} <= names


def test_boxes_are_valid(result):
    height, width = result.orig_shape
    assert len(result.boxes) > 0
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        assert 0 <= x1 < x2 <= width
        assert 0 <= y1 < y2 <= height
        assert 0.25 <= float(box.conf) <= 1

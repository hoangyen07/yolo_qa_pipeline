import logging
import math

import pytest

from src.metrics import calculate_iou

logger = logging.getLogger(__name__)

VALID_BOX = (0, 0, 10, 10)

# Each case: box_a, box_b, expected IoU
IOU_CASES = [
    pytest.param(VALID_BOX, (0, 0, 10, 10), 1.0, id="identical"),
    pytest.param(VALID_BOX, (20, 20, 30, 30), 0.0, id="separated_diagonally"),
    pytest.param(VALID_BOX, (10, 0, 20, 10), 0.0, id="touching_edge"),
    pytest.param(VALID_BOX, (10, 10, 20, 20), 0.0, id="touching_corner"),
    pytest.param(VALID_BOX, (5, 0, 15, 10), 50 / 150, id="horizontal_overlap"),
    pytest.param(VALID_BOX, (5, 5, 15, 15), 25 / 175, id="diagonal_overlap"),
    pytest.param(VALID_BOX, (4, 2, 12, 8), 36 / 112, id="different_sizes"),
    pytest.param(VALID_BOX, (2, 2, 4, 4), 4 / 100, id="fully_inside"),
    pytest.param(
        (0.5, 0.5, 2.5, 2.5), (1.5, 1.5, 3.5, 3.5), 1 / 7, id="float_coordinates"
    ),
    pytest.param(
        (-10, -5, 0, 5), (-4, -5, 6, 5), 40 / 160, id="negative_coordinates"
    ),
]


@pytest.mark.parametrize("invalid_position", ["first", "second"])
@pytest.mark.parametrize("invalid_box, message", [
    pytest.param((0, 0, 10), "4 coordinates", id="missing_coordinate"),
    pytest.param((0, 0, 10, 10, 10), "4 coordinates", id="extra_coordinate"),
    pytest.param((10, 0, 0, 10), "x2 > x1", id="reversed_x"),
    pytest.param((0, 10, 10, 0), "y2 > y1", id="reversed_y"),
    pytest.param((5, 0, 5, 10), "x2 > x1", id="zero_width"),
    pytest.param((0, 5, 10, 5), "y2 > y1", id="zero_height"),
    pytest.param((0, 0, math.nan, 10), "finite", id="nan"),
    pytest.param((0, 0, math.inf, 10), "finite", id="positive_infinity"),
    pytest.param((-math.inf, 0, 10, 10), "finite", id="negative_infinity"),
])
def test_invalid_box_raises_error(invalid_box, message, invalid_position):
    if invalid_position == "first":
        boxes = (invalid_box, VALID_BOX)
    else:
        boxes = (VALID_BOX, invalid_box)

    logger.info("Input: %s", boxes)
    with pytest.raises(ValueError, match=message) as error:
        calculate_iou(*boxes)

    logger.info("Raised: %s", error.value)


@pytest.mark.parametrize("box_a, box_b, expected", IOU_CASES)
def test_iou_values(box_a, box_b, expected):
    assert calculate_iou(box_a, box_b) == pytest.approx(expected)
    assert calculate_iou(box_b, box_a) == pytest.approx(expected)


@pytest.mark.parametrize("box_a, box_b, _expected", IOU_CASES)
def test_iou_is_between_zero_and_one(box_a, box_b, _expected):
    assert 0.0 <= calculate_iou(box_a, box_b) <= 1.0


@pytest.mark.parametrize("dx, dy", [
    pytest.param(100, 50, id="positive_shift"),
    pytest.param(-100, -50, id="negative_shift"),
    pytest.param(3.5, -7.25, id="float_shift"),
])
@pytest.mark.parametrize("box_a, box_b, _expected", IOU_CASES)
def test_iou_is_translation_invariant(box_a, box_b, _expected, dx, dy):
    """Moving both boxes by the same offset must not change IoU."""
    def shift(box):
        x1, y1, x2, y2 = box
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    original = calculate_iou(box_a, box_b)

    assert calculate_iou(shift(box_a), shift(box_b)) == pytest.approx(original)


@pytest.mark.parametrize("factor", [0.5, 2, 100])
@pytest.mark.parametrize("box_a, box_b, _expected", IOU_CASES)
def test_iou_is_scale_invariant(box_a, box_b, _expected, factor):
    """Scaling both boxes by the same factor must not change IoU."""
    def scale(box):
        return tuple(value * factor for value in box)

    original = calculate_iou(box_a, box_b)

    assert calculate_iou(scale(box_a), scale(box_b)) == pytest.approx(original)

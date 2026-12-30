import pytest

from src.labels import Annotation, find_label_errors, parse_labels

VALID_LINE = "0 0.5 0.5 0.2 0.4"


@pytest.mark.parametrize("text", [
    pytest.param("", id="background_image"),
    pytest.param(VALID_LINE, id="one_object"),
    pytest.param(f"{VALID_LINE}\n79 0.5 0.5 1 1\n", id="last_class_full_image"),
])
def test_valid_labels_have_no_errors(text):
    assert find_label_errors(text) == []


@pytest.mark.parametrize("line, message", [
    pytest.param("0 0.5 0.5 0.2", "expected 5 values", id="missing_value"),
    pytest.param("0 0.5 0.5 0.2 0.4 0.9", "expected 5 values", id="extra_value"),
    pytest.param("80 0.5 0.5 0.2 0.4", "class ID", id="class_too_high"),
    pytest.param("-1 0.5 0.5 0.2 0.4", "class ID", id="negative_class"),
    pytest.param("1.5 0.5 0.5 0.2 0.4", "class ID", id="fractional_class"),
    pytest.param("0 abc 0.5 0.2 0.4", "must be numbers", id="not_a_number"),
    pytest.param("0 nan 0.5 0.2 0.4", "finite", id="nan"),
    pytest.param("0 0.5 0.5 0 0.4", "positive", id="zero_width"),
    pytest.param("0 0.5 0.5 0.2 -0.4", "positive", id="negative_height"),
    pytest.param("0 0.95 0.5 0.2 0.4", "outside", id="past_right_edge"),
    pytest.param("0 0.5 0.1 0.2 0.4", "outside", id="past_top_edge"),
])
def test_invalid_line_is_reported(line, message):
    errors = find_label_errors(f"{VALID_LINE}\n{line}")

    assert len(errors) == 1
    assert errors[0].startswith("line 2:")
    assert message in errors[0]


def test_duplicate_label_is_reported():
    errors = find_label_errors(f"{VALID_LINE}\n{VALID_LINE}")

    assert errors == ["line 2: duplicate label"]


def test_parse_labels():
    assert parse_labels(f"{VALID_LINE}\n79 0.5 0.5 1 1\n") == [
        Annotation(class_id=0, cx=0.5, cy=0.5, width=0.2, height=0.4),
        Annotation(class_id=79, cx=0.5, cy=0.5, width=1.0, height=1.0),
    ]


def test_parse_background_image():
    assert parse_labels("") == []


def test_parse_rejects_invalid_labels():
    with pytest.raises(ValueError, match="line 1: class ID"):
        parse_labels("80 0.5 0.5 0.2 0.4")


@pytest.mark.parametrize("values, image_size, expected", [
    pytest.param((0.5, 0.5, 0.2, 0.4), (100, 100), (40, 30, 60, 70), id="square"),
    pytest.param((0.5, 0.5, 0.2, 0.4), (200, 100), (80, 30, 120, 70), id="wide"),
    pytest.param((0.5, 0.5, 1, 1), (640, 480), (0, 0, 640, 480), id="full_image"),
])
def test_convert_to_pixel_corners(values, image_size, expected):
    box = Annotation(0, *values).to_xyxy(*image_size)

    assert box == pytest.approx(expected)

import pytest

from src.metrics import calculate_iou


@pytest.mark.parametrize("invalid_box", [
    (0, 0, 10),        # thiếu toạ độ
    (10, 0, 0, 10),    # x2 < x1
    (0, 10, 10, 0),    # y2 < y1
    (5, 0, 5, 10),     # chiều rộng bằng 0
])
def test_invalid_box_raises_error(invalid_box):
    valid_box = (0, 0, 10, 10)

    with pytest.raises(ValueError):
        calculate_iou(invalid_box, valid_box)

    with pytest.raises(ValueError):
        calculate_iou(valid_box, invalid_box)


def test_partial_overlap():
    box_a = (0, 0, 10, 10)
    box_b = (4, 2, 12, 8)
    
    assert calculate_iou(box_a, box_b) == pytest.approx(36/112)

    
@pytest.mark.parametrize("box_b, expected", [
    ((0, 0, 10, 10), 1.0),          # trùng khít
    ((20, 20, 30, 30), 0.0),        # tách rời theo đường chéo
    ((10, 0, 20, 10), 0.0),         # chỉ chạm cạnh
    ((5, 5, 15, 15), 25 / 175),     # chồng một phần
    ((2, 2, 4, 4), 4 / 100),        # nằm gọn bên trong
])
def test_iou_values(box_b, expected):
    box_a = (0, 0, 10, 10)

    assert calculate_iou(box_a, box_b) == pytest.approx(expected)
    assert calculate_iou(box_b, box_a) == pytest.approx(expected)
import math
from collections.abc import Sequence


def _validate_box(box: Sequence[float]) -> None:
    if len(box) != 4:
        raise ValueError(f"Expected 4 coordinates, got {len(box)}")

    if not all(math.isfinite(value) for value in box):
        raise ValueError(f"Expected finite coordinates, got {box}")

    x1, y1, x2, y2 = box

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Expected x2 > x1 and y2 > y1, got {box}")


def calculate_iou(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """
    Calculate Intersection over Union between two bounding boxes.

    Args:
        box_a: Bounding box in xyxy format.
        box_b: Bounding box in xyxy format.

    Returns:
        IoU score between 0.0 and 1.0.

    Raises:
        ValueError: If a bounding box is invalid.
    """
    # Validate bounding boxes
    _validate_box(box_a)
    _validate_box(box_b)

    # Calculate intersection coordinates
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    # Calculate intersection area
    intersection_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    # Calculate individual box areas
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    # Calculate union area
    union_area = area_a + area_b - intersection_area

    # Return IoU score
    return intersection_area / union_area


def calculate_precision(tp: int, fp: int) -> float:
    """
    Calculate precision.

    Args:
        tp: Number of true positives.
        fp: Number of false positives.

    Returns:
        Precision score between 0.0 and 1.0.
        Returns 0.0 when there are no predictions.

    Raises:
        ValueError: If tp or fp is negative.
    """
    if tp < 0 or fp < 0:
        raise ValueError("TP and FP must be non-negative")

    denominator = tp + fp

    if denominator == 0:
        return 0.0

    return tp / denominator


def calculate_recall(tp: int, fn: int) -> float:
    """
    Calculate recall.

    Args:
        tp: Number of true positives.
        fn: Number of false negatives.

    Returns:
        Recall score between 0.0 and 1.0.
        Returns 0.0 when there are no ground truths.

    Raises:
        ValueError: If tp or fn is negative.
    """
    if tp < 0 or fn < 0:
        raise ValueError("TP and FN must be non-negative")

    denominator = tp + fn
    if denominator == 0:
        return 0.0

    return tp / denominator


def calculate_f1(
    precision: float,
    recall: float,
) -> float:
    """
    Calculate F1 score, the harmonic mean of precision and recall.

    Args:
        precision: Precision score between 0.0 and 1.0.
        recall: Recall score between 0.0 and 1.0.

    Returns:
        F1 score between 0.0 and 1.0.
        Returns 0.0 when precision and recall are both 0.0.

    Raises:
        ValueError: If precision or recall is outside [0, 1].
    """
    if not (0 <= precision <= 1 and 0 <= recall <= 1):
        raise ValueError("Precision and recall must be in range [0, 1]")

    denominator = precision + recall
    if denominator == 0:
        return 0.0

    return 2 * precision * recall / denominator

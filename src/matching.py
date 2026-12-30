from dataclasses import dataclass
from collections.abc import Sequence
from src.metrics import calculate_iou

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class GroundTruth:
    bbox: Box
    class_id: int


@dataclass(frozen=True)
class Prediction:
    bbox: Box
    class_id: int
    confidence: float


@dataclass(frozen=True)
class MatchResult:
    tp: int
    fp: int
    fn: int
    

def match_predictions(
    predictions: Sequence[Prediction],
    ground_truths: Sequence[GroundTruth],
    iou_threshold: float = 0.5,
) -> MatchResult:
    """
    Match predictions with ground truths
    for a single image.

    Rules:
        - Process higher confidence first.
        - Match same class only.
        - IoU must meet threshold.
        - Each ground truth can be matched once.
        - Select highest IoU among eligible GTs.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError(f"IoU threshold must be in range (0, 1], got {iou_threshold}")

    sorted_predictions =  sorted(predictions, key=lambda p: p.confidence, reverse=True)

    matched: set[int] = set()
        
    for prediction in sorted_predictions:
        best_iou = 0.0
        best_index = None

        for index, ground_truth in enumerate(ground_truths):
            if index in matched:
                continue
            if ground_truth.class_id != prediction.class_id:
                continue

            iou = calculate_iou(prediction.bbox, ground_truth.bbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None:
            matched.add(best_index)
    
    tp = len(matched)
    fp = len(predictions) - tp
    fn = len(ground_truths) - tp
    
    return MatchResult(tp=tp, fp=fp, fn=fn)
    
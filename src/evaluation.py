"""Score a model on labelled images with the project's own metrics."""
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.inference import predict
from src.labels import parse_labels
from src.matching import GroundTruth, MatchResult, Prediction, match_predictions
from src.metrics import calculate_precision, calculate_recall

LOWEST_CONFIDENCE = 0.001  # keep almost everything; thresholds are applied later


@dataclass(frozen=True)
class ImageSample:
    """What the model found in one image, and what is really there."""

    predictions: list[Prediction]
    ground_truths: list[GroundTruth]


def to_predictions(result) -> list[Prediction]:
    """Convert the YOLO result of one image."""
    boxes = result.boxes
    return [
        Prediction(bbox=tuple(bbox), class_id=int(class_id), confidence=confidence)
        for bbox, class_id, confidence in zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), strict=True
        )
    ]


def load_samples(model, dataset_dir: Path, imgsz: int = 640) -> list[ImageSample]:
    """Run the model on every image in a folder with images/ and labels/."""
    image_paths = sorted((dataset_dir / "images").glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No images in {dataset_dir / 'images'}")

    samples = []
    for image_path in image_paths:
        result = predict(model, str(image_path), conf=LOWEST_CONFIDENCE, imgsz=imgsz)[0]
        height, width = result.orig_shape
        label_path = dataset_dir / "labels" / f"{image_path.stem}.txt"
        ground_truths = [
            GroundTruth(annotation.to_xyxy(width, height), annotation.class_id)
            for annotation in parse_labels(label_path.read_text())
        ]
        samples.append(ImageSample(to_predictions(result), ground_truths))
    return samples


def count_matches(
    samples: Sequence[ImageSample], confidence: float, class_id: int | None = None
) -> MatchResult:
    """Add up TP, FP and FN over all images, optionally for one class only."""
    tp = fp = fn = 0
    for sample in samples:
        result = match_predictions(
            [
                p for p in sample.predictions
                if p.confidence >= confidence and class_id in (None, p.class_id)
            ],
            [g for g in sample.ground_truths if class_id in (None, g.class_id)],
        )
        tp += result.tp
        fp += result.fp
        fn += result.fn
    return MatchResult(tp=tp, fp=fp, fn=fn)


def score_overall(
    samples: Sequence[ImageSample], confidence: float
) -> tuple[float, float]:
    """Precision and recall over all objects. Common classes weigh more."""
    counts = count_matches(samples, confidence)
    return (
        calculate_precision(counts.tp, counts.fp),
        calculate_recall(counts.tp, counts.fn),
    )


def score_class_average(
    samples: Sequence[ImageSample], confidence: float
) -> tuple[float, float]:
    """Mean precision and recall over the labelled classes, all weighing the same."""
    class_ids = {g.class_id for sample in samples for g in sample.ground_truths}
    if not class_ids:
        raise ValueError("No labelled objects to score")

    counts = [count_matches(samples, confidence, class_id) for class_id in class_ids]
    precision = sum(calculate_precision(c.tp, c.fp) for c in counts) / len(counts)
    recall = sum(calculate_recall(c.tp, c.fn) for c in counts) / len(counts)
    return precision, recall

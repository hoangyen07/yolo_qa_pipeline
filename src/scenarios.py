"""Score the difficult situations of the golden dataset one by one.

An average over all images can hide that a model has become blind in the dark.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageStat

from src.evaluation import ImageSample, count_matches
from src.labels import parse_labels
from src.matching import Box, GroundTruth
from src.metrics import calculate_iou, calculate_recall

SCENARIOS = ("background", "dark", "crowded", "small", "overlap")

DARK_BRIGHTNESS = 80  # mean gray level, 0-255
SMALL_AREA = 32**2  # COCO definition of a small object, in pixels
MIN_SMALL_OBJECTS = 3
CROWDED_OBJECTS = 15
OVERLAP_IOU = 0.3  # overlapping labels hint at occlusion


@dataclass(frozen=True)
class LabelledImage:
    path: Path
    labels: tuple[GroundTruth, ...]
    brightness: float

    @property
    def classes(self) -> set[int]:
        return {label.class_id for label in self.labels}

    @property
    def small_objects(self) -> int:
        return sum(box_area(label.bbox) < SMALL_AREA for label in self.labels)

    @property
    def max_overlap(self) -> float:
        pairs = combinations(self.labels, 2)
        return max((calculate_iou(a.bbox, b.bbox) for a, b in pairs), default=0.0)

    @property
    def scenarios(self) -> list[str]:
        checks = {
            "background": not self.labels,
            "dark": self.brightness < DARK_BRIGHTNESS,
            "crowded": len(self.labels) >= CROWDED_OBJECTS,
            "small": self.small_objects >= MIN_SMALL_OBJECTS,
            "overlap": self.max_overlap >= OVERLAP_IOU,
        }
        return [name for name in SCENARIOS if checks[name]]


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def load_labelled_image(image_path: Path, label_path: Path) -> LabelledImage:
    with Image.open(image_path) as image:
        width, height = image.size
        brightness = ImageStat.Stat(image.convert("L")).mean[0]

    # An image without a label file is a background image.
    text = label_path.read_text() if label_path.exists() else ""
    labels = [
        GroundTruth(annotation.to_xyxy(width, height), annotation.class_id)
        for annotation in parse_labels(text)
    ]

    return LabelledImage(image_path, tuple(labels), brightness)


def find_scenarios(dataset_dir: Path) -> list[list[str]]:
    """List the scenarios of each image, in the same order as load_samples."""
    return [
        load_labelled_image(path, dataset_dir / "labels" / f"{path.stem}.txt").scenarios
        for path in sorted((dataset_dir / "images").glob("*.jpg"))
    ]


def score_scenarios(
    samples: Sequence[ImageSample],
    scenarios: Sequence[Sequence[str]],
    confidence: float,
) -> dict[str, dict]:
    """
    Count what the model finds in the images of each scenario.

    Args:
        samples: Predictions and labels of each image.
        scenarios: Scenarios of each image, in the same order.
        confidence: Detections below this are ignored.

    Returns:
        Images, objects, false positives and recall of each scenario. Recall is
        None if there are no objects to find.
    """
    scores = {}
    for name in SCENARIOS:
        selected = [
            sample
            for sample, names in zip(samples, scenarios, strict=True)
            if name in names
        ]
        counts = count_matches(selected, confidence)
        objects = counts.tp + counts.fn
        scores[name] = {
            "images": len(selected),
            "objects": objects,
            "false_positives": counts.fp,
            "recall": (
                round(calculate_recall(counts.tp, counts.fn), 6) if objects else None
            ),
        }
    return scores

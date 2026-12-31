"""Suggest a varied set of COCO128 images for the golden dataset.

Nothing is added to the golden dataset. The script writes images with their
labels drawn on top, plus a CSV to fill in while reviewing them by hand.

Usage:
    python -m scripts.suggest_golden
"""
import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageStat
from ultralytics import settings
from ultralytics.utils import ROOT, YAML

from src.labels import parse_labels
from src.matching import Box, GroundTruth
from src.metrics import calculate_iou
from src.paths import ARTIFACTS_DIR

DEFAULT_SOURCE = Path(settings["datasets_dir"]) / "coco128"
DEFAULT_OUTPUT = ARTIFACTS_DIR / "golden_candidates"

DARK_BRIGHTNESS = 80  # mean gray level, 0-255
SMALL_AREA = 32**2  # COCO definition of a small object, in pixels
MIN_SMALL_OBJECTS = 3
CROWDED_OBJECTS = 15
OVERLAP_IOU = 0.3  # overlapping labels hint at occlusion

# Images to pick per tag, rarest first. Remaining slots add new classes.
QUOTAS = {"background": 2, "dark": 8, "crowded": 8, "small": 8, "overlap": 8}


@dataclass(frozen=True)
class Candidate:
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
    def tags(self) -> list[str]:
        checks = {
            "background": not self.labels,
            "dark": self.brightness < DARK_BRIGHTNESS,
            "crowded": len(self.labels) >= CROWDED_OBJECTS,
            "small": self.small_objects >= MIN_SMALL_OBJECTS,
            "overlap": self.max_overlap >= OVERLAP_IOU,
        }
        return [tag for tag, matches in checks.items() if matches]


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def load_candidate(image_path: Path, label_path: Path) -> Candidate:
    with Image.open(image_path) as image:
        width, height = image.size
        brightness = ImageStat.Stat(image.convert("L")).mean[0]

    # An image without a label file is a background image.
    text = label_path.read_text() if label_path.exists() else ""
    labels = [
        GroundTruth(annotation.to_xyxy(width, height), annotation.class_id)
        for annotation in parse_labels(text)
    ]

    return Candidate(image_path, tuple(labels), brightness)


def select(candidates: list[Candidate], count: int) -> list[tuple[Candidate, str]]:
    """Fill the tag quotas, then add images that bring the most new classes."""
    selected: list[tuple[Candidate, str]] = []
    remaining = list(candidates)
    seen: set[int] = set()

    def pick(pool: list[Candidate], reason: str) -> None:
        best = max(pool, key=lambda c: len(c.classes - seen))
        selected.append((best, reason))
        remaining.remove(best)
        seen.update(best.classes)

    for tag, quota in QUOTAS.items():
        for _ in range(quota):
            pool = [c for c in remaining if tag in c.tags]
            if pool and len(selected) < count:
                pick(pool, tag)

    while remaining and len(selected) < count:
        pick(remaining, "variety")

    return selected


def draw_preview(candidate: Candidate, names: dict[int, str], output: Path) -> None:
    with Image.open(candidate.path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=14)
    for label in candidate.labels:
        x1, y1, _, _ = label.bbox
        text = names[label.class_id]
        position = (x1, max(0, y1 - 16))
        draw.rectangle(label.bbox, outline="red", width=2)
        draw.rectangle(draw.textbbox(position, text, font=font), fill="red")
        draw.text(position, text, fill="white", font=font)
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()

    image_dir = args.source / "images" / "train2017"
    label_dir = args.source / "labels" / "train2017"
    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        parser.error(f"no images found in {image_dir}")
    if not 1 <= args.count <= len(images):
        parser.error(f"--count must be between 1 and {len(images)}")

    review_file = args.output / "review.csv"
    if review_file.exists():
        parser.error(f"{review_file} already exists; move it to keep your notes")

    candidates = [load_candidate(p, label_dir / f"{p.stem}.txt") for p in images]
    selected = select(candidates, args.count)
    names = YAML.load(ROOT / "cfg" / "datasets" / "coco128.yaml")["names"]

    args.output.mkdir(parents=True, exist_ok=True)
    with review_file.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["image", "reason", "tags", "objects", "small_objects", "keep", "notes"]
        )
        for candidate, reason in selected:
            draw_preview(candidate, names, args.output / candidate.path.name)
            writer.writerow([
                candidate.path.name,
                reason,
                " ".join(candidate.tags),
                len(candidate.labels),
                candidate.small_objects,
                "",
                "",
            ])

    classes = set().union(*(c.classes for c, _ in selected))
    print(f"Suggested {len(selected)} of {len(candidates)} images")
    print(f"Classes covered: {len(classes)}")
    for tag in QUOTAS:
        print(f"  {tag}: {sum(tag in c.tags for c, _ in selected)}")
    print(f"Review: {review_file}")


if __name__ == "__main__":
    main()

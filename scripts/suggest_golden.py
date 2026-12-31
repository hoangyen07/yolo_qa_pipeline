"""Suggest a varied set of COCO128 images for the golden dataset.

Nothing is added to the golden dataset. The script writes images with their
labels drawn on top, plus a CSV to fill in while reviewing them by hand.

Usage:
    python -m scripts.suggest_golden
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import settings
from ultralytics.utils import ROOT, YAML

from src.paths import ARTIFACTS_DIR
from src.scenarios import LabelledImage, load_labelled_image

DEFAULT_SOURCE = Path(settings["datasets_dir"]) / "coco128"
DEFAULT_OUTPUT = ARTIFACTS_DIR / "golden_candidates"

# Images to pick per tag, rarest first. Remaining slots add new classes.
QUOTAS = {"background": 2, "dark": 8, "crowded": 8, "small": 8, "overlap": 8}


def select(candidates: list[LabelledImage], count: int) -> list[tuple[LabelledImage, str]]:
    """Fill the tag quotas, then add images that bring the most new classes."""
    selected: list[tuple[LabelledImage, str]] = []
    remaining = list(candidates)
    seen: set[int] = set()

    def pick(pool: list[LabelledImage], reason: str) -> None:
        best = max(pool, key=lambda c: len(c.classes - seen))
        selected.append((best, reason))
        remaining.remove(best)
        seen.update(best.classes)

    for tag, quota in QUOTAS.items():
        for _ in range(quota):
            pool = [c for c in remaining if tag in c.scenarios]
            if pool and len(selected) < count:
                pick(pool, tag)

    while remaining and len(selected) < count:
        pick(remaining, "variety")

    return selected


def draw_preview(candidate: LabelledImage, names: dict[int, str], output: Path) -> None:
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

    candidates = [load_labelled_image(p, label_dir / f"{p.stem}.txt") for p in images]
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
                " ".join(candidate.scenarios),
                len(candidate.labels),
                candidate.small_objects,
                "",
                "",
            ])

    classes = set().union(*(c.classes for c, _ in selected))
    print(f"Suggested {len(selected)} of {len(candidates)} images")
    print(f"Classes covered: {len(classes)}")
    for tag in QUOTAS:
        print(f"  {tag}: {sum(tag in c.scenarios for c, _ in selected)}")
    print(f"Review: {review_file}")


if __name__ == "__main__":
    main()

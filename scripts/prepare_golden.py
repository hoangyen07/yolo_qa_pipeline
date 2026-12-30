"""Copy the golden images from COCO128, downloading it if needed.

The images are not committed. The label files decide which ones are copied.

Usage:
    python -m scripts.prepare_golden
"""
import shutil
from pathlib import Path

from ultralytics.data.utils import check_det_dataset

GOLDEN_DIR = Path("assets/datasets/golden")


def main() -> None:
    source_dir = Path(check_det_dataset("coco128.yaml")["train"])
    image_dir = GOLDEN_DIR / "images"
    image_dir.mkdir(exist_ok=True)

    labels = sorted((GOLDEN_DIR / "labels").glob("*.txt"))
    for label in labels:
        shutil.copy2(source_dir / f"{label.stem}.jpg", image_dir)

    print(f"Copied {len(labels)} images to {image_dir}")


if __name__ == "__main__":
    main()

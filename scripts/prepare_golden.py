"""Copy the golden images from COCO128 unless the right ones are already there.

The images are not committed. The label files decide which ones are copied, and
COCO128 is only downloaded if they are needed.

Usage:
    python -m scripts.prepare_golden
"""
import shutil
import sys
from pathlib import Path

from ultralytics.data.utils import check_det_dataset

from src.artifacts import ArtifactError, verify_dataset
from src.paths import ASSETS_MANIFEST_PATH, GOLDEN_DIR
from src.quality_gate import load_json


def prepare_golden(root: Path, fingerprint: str) -> str:
    """
    Returns:
        What was done: "already valid" or "copied".

    Raises:
        ArtifactError: If the dataset is still not the expected one afterwards.
    """
    try:
        verify_dataset(root, fingerprint)
        return "already valid"
    except ArtifactError:
        pass

    source_dir = Path(check_det_dataset("coco128.yaml")["train"])
    image_dir = root / "images"
    image_dir.mkdir(exist_ok=True)
    for label in sorted((root / "labels").glob("*.txt")):
        shutil.copy2(source_dir / f"{label.stem}.jpg", image_dir)

    verify_dataset(root, fingerprint)
    return "copied"


def main() -> int:
    fingerprint = load_json(ASSETS_MANIFEST_PATH)["datasets"]["golden"]["fingerprint"]
    try:
        action = prepare_golden(GOLDEN_DIR, fingerprint)
    except ArtifactError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Golden images {action}: {GOLDEN_DIR / 'images'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

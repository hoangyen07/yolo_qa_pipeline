"""Compare the project's precision and recall with Ultralytics on the golden set.

See docs/metric_cross_check.md for why the numbers differ.

Usage:
    python -m scripts.cross_check_metrics
"""
import json
import shutil
import tempfile
from pathlib import Path

from ultralytics.utils.metrics import smooth

from src.evaluation import (
    count_matches,
    load_samples,
    score_class_average,
    score_overall,
)
from src.inference import load_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "yolo26n.pt"
GOLDEN_DIR = PROJECT_ROOT / "assets" / "datasets" / "golden"
DEFAULT_CONFIDENCE = 0.25


def score_with_ultralytics(
    model_path: Path, dataset_dir: Path
) -> tuple[float, float, float]:
    """Return precision, recall and the confidence Ultralytics chose for them."""
    model = load_model(str(model_path))
    with tempfile.TemporaryDirectory() as folder:
        # Ultralytics writes a cache file next to the labels, so work on a copy
        root = Path(folder).resolve()
        for name in ("images", "labels"):
            shutil.copytree(dataset_dir / name, root / name)
        config = root / "dataset.yaml"
        config.write_text(json.dumps({  # JSON is valid YAML
            "path": str(root),
            "train": "images",
            "val": "images",
            "names": model.names,
        }))
        box = model.val(
            data=str(config),
            device="cpu",
            batch=1,
            workers=0,
            plots=False,
            verbose=False,
            project=str(root / "runs"),
        ).box

    # Same rule as Ultralytics: the confidence with the best smoothed mean F1
    best = smooth(box.f1_curve.mean(0), 0.1).argmax()
    return float(box.mp), float(box.mr), float(box.px[best])


def main() -> None:
    samples = load_samples(load_model(str(MODEL_PATH)), GOLDEN_DIR)
    precision, recall, confidence = score_with_ultralytics(MODEL_PATH, GOLDEN_DIR)

    rows = [
        (f"Project, all objects, conf {DEFAULT_CONFIDENCE}",
         *score_overall(samples, DEFAULT_CONFIDENCE)),
        (f"Project, all objects, conf {confidence:.3f}",
         *score_overall(samples, confidence)),
        (f"Project, class average, conf {confidence:.3f}",
         *score_class_average(samples, confidence)),
        (f"Ultralytics, conf {confidence:.3f}", precision, recall),
    ]
    print(f"\n{len(samples)} images, {count_matches(samples, DEFAULT_CONFIDENCE)}")
    print(f"\n{'Method':<38}{'Precision':>10}{'Recall':>10}")
    for name, row_precision, row_recall in rows:
        print(f"{name:<38}{row_precision:>10.3f}{row_recall:>10.3f}")


if __name__ == "__main__":
    main()

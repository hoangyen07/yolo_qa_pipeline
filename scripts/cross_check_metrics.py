"""Compare the project's precision and recall with Ultralytics on the golden set.

See docs/metric_cross_check.md for why the numbers differ.

Usage:
    python -m scripts.cross_check_metrics
"""
import tempfile
from pathlib import Path

from ultralytics.utils.metrics import smooth

from src.dataset import temporary_yolo_dataset
from src.evaluation import (
    count_matches,
    load_samples,
    score_class_average,
    score_overall,
)
from src.inference import load_model, load_project_model
from src.paths import GOLDEN_DIR, MODEL_PATH

DEFAULT_CONFIDENCE = 0.25


def score_with_ultralytics(
    model_path: Path, dataset_dir: Path
) -> tuple[float, float, float]:
    """Return precision, recall and the confidence Ultralytics chose for them."""
    model = load_model(model_path)
    with (
        temporary_yolo_dataset(dataset_dir, model.names) as config,
        tempfile.TemporaryDirectory() as output_dir,
    ):
        box = model.val(
            data=config,
            device="cpu",
            batch=1,
            workers=0,
            plots=False,
            verbose=False,
            project=output_dir,
        ).box

    # Same rule as Ultralytics: the confidence with the best smoothed mean F1
    best = smooth(box.f1_curve.mean(0), 0.1).argmax()
    return float(box.mp), float(box.mr), float(box.px[best])


def main() -> None:
    samples = load_samples(load_project_model(), GOLDEN_DIR)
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

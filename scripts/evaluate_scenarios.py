"""Score the difficult situations of the golden set and compare with the baseline.

Usage:
    python -m scripts.evaluate_scenarios
    python -m scripts.evaluate_scenarios --save-baseline --reason "what changed"
"""
import argparse
import sys
from collections.abc import Sequence

from scripts.evaluate_model import IMAGE_SIZE, DatasetError, check_golden
from src.artifacts import dataset_fingerprint
from src.evaluation import ImageSample, load_samples
from src.inference import load_project_model
from src.paths import (
    ASSETS_MANIFEST_PATH,
    GOLDEN_DIR,
    SCENARIO_BASELINE_PATH,
    THRESHOLDS_PATH,
)
from src.quality_gate import check_scenarios, load_json, save_json
from src.scenarios import find_scenarios, score_scenarios

CONFIDENCE = 0.25  # the default of Ultralytics, as in normal use


def build_scenario_report(
    samples: Sequence[ImageSample], imgsz: int = IMAGE_SIZE
) -> dict:
    """Args: samples of the golden dataset, and the input size they were made with."""
    return {
        "model": load_json(ASSETS_MANIFEST_PATH)["model"],
        "dataset": "golden",
        "dataset_fingerprint": dataset_fingerprint(GOLDEN_DIR),
        "settings": {"confidence": CONFIDENCE, "iou": 0.5},
        "imgsz": imgsz,
        "scenarios": score_scenarios(samples, find_scenarios(GOLDEN_DIR), CONFIDENCE),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--reason", help="needed to accept lower or incomparable scores")
    args = parser.parse_args()

    try:
        check_golden(GOLDEN_DIR)
    except DatasetError as error:
        print(error, file=sys.stderr)
        return 1
    samples = load_samples(load_project_model(), GOLDEN_DIR, args.imgsz)
    report = build_scenario_report(samples, args.imgsz)

    problems = {}
    if SCENARIO_BASELINE_PATH.exists():
        config = load_json(THRESHOLDS_PATH)["scenarios"]
        try:
            problems = check_scenarios(report, load_json(SCENARIO_BASELINE_PATH), config)
        except ValueError as error:
            problems = {"all": [str(error)]}

    print(f"\n{'Scenario':<12}{'Images':>8}{'Objects':>9}{'Recall':>9}{'FP':>5}")
    for name, scores in report["scenarios"].items():
        recall = "-" if scores["recall"] is None else f"{scores['recall']:.3f}"
        print(f"{name:<12}{scores['images']:>8}{scores['objects']:>9}{recall:>9}"
              f"{scores['false_positives']:>5}")
    failed = [f"{name}: {text}" for name, texts in problems.items() for text in texts]
    print(*failed, sep="\n")

    if args.save_baseline and (args.reason or not failed):
        if args.reason:
            report["reason"] = args.reason
        save_json(SCENARIO_BASELINE_PATH, report)
        print(f"Saved baseline to {SCENARIO_BASELINE_PATH}")
        return 0
    print(f"Scenario gate: {'FAILED' if failed else 'PASSED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

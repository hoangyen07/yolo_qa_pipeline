"""Combine the results of a test run into one report with a final verdict.

The verdict is PASSED only if everything needed to prove it is there. Missing or
unreadable results count as a failure, so they cannot turn CI green.
"""
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from src.quality_gate import check_quality, evaluate_class_quality, load_json

PASSED = "PASSED"
FAILED = "FAILED"

# Datasets that each suite has to evaluate
SUITE_DATASETS = {
    "smoke": ("smoke",),
    "full": ("smoke", "golden", "coco128"),
    "performance": (),
    "stress": (),
}


def build_quality_report(
    suite: str,
    exit_code: int,
    reports_dir: Path,
    baseline_dir: Path,
    thresholds: dict,
    partial: bool = False,
) -> dict:
    """
    Args:
        suite: Name of the test suite.
        exit_code: Exit code of pytest.
        reports_dir: Folder with <suite>.xml and metrics-<dataset>.json.
        baseline_dir: Folder with the baselines.
        thresholds: Contents of configs/quality_thresholds.json.
        partial: Only some tests were selected, so scores may be absent.
    """
    problems = []
    if exit_code != 0:
        problems.append(f"pytest ended with exit code {exit_code}")

    tests, test_problems = _read_tests(reports_dir / f"{suite}.xml")
    problems += test_problems

    evaluations = []
    for dataset in SUITE_DATASETS[suite]:
        path = reports_dir / f"metrics-{dataset}.json"
        if partial and not path.exists():
            continue
        evaluation = _evaluate(dataset, path, baseline_dir, thresholds)
        evaluations.append(evaluation)
        problems += [f"{dataset}: {p}" for p in evaluation["gate"]["problems"]]

    return {
        "suite": suite,
        "partial": partial,
        "gate": {"result": FAILED if problems else PASSED, "problems": problems},
        "tests": tests,
        "thresholds": thresholds,
        "evaluations": evaluations,
    }


def _read_tests(path: Path) -> tuple[dict | None, list[str]]:
    try:
        cases = list(ET.parse(path).iter("testcase"))
    except (OSError, ET.ParseError) as error:
        return None, [f"test report {path.name} is unusable ({type(error).__name__})"]

    tests = {"passed": 0, "failed": 0, "skipped": 0, "failed_names": []}
    for case in cases:
        if case.find("failure") is not None or case.find("error") is not None:
            tests["failed"] += 1
            tests["failed_names"].append(f"{case.get('classname')}::{case.get('name')}")
        elif case.find("skipped") is not None:
            tests["skipped"] += 1
        else:
            tests["passed"] += 1

    problems = []
    if tests["failed"]:
        problems.append(f"{tests['failed']} tests failed")
    if not tests["passed"]:
        problems.append("no test passed")
    return tests, problems


def _evaluate(
    dataset: str, path: Path, baseline_dir: Path, thresholds: dict
) -> dict:
    """Compare the scores in one file with the baseline of the dataset."""
    evaluation = {"dataset": dataset}
    try:
        report = load_json(path)
        baseline = load_json(baseline_dir / f"yolo26n_{dataset}.json")
        problems = [
            f"{name}: invalid score ({value})"
            for name, value in report["metrics"].items()
            if not _is_score(value) and name not in thresholds["max_drop"]
        ]
        problems += check_quality(report, baseline, thresholds)
        evaluation |= {
            "dataset_version": report.get("dataset_version"),
            "dataset_fingerprint": report.get("dataset_fingerprint"),
            "model": report["model"],
            "settings": report["settings"],
            "metrics": {
                name: value if _is_score(value) else None
                for name, value in report["metrics"].items()
            },
            "baseline": {key: baseline[key] for key in ("model", "settings", "metrics")},
            "critical_classes": _critical_classes(report, baseline, thresholds),
        }
    except FileNotFoundError as error:
        problems = [f"{Path(error.filename).name} is missing"]
    except json.JSONDecodeError:
        problems = ["the scores or the baseline are not valid JSON"]
    except (KeyError, TypeError, AttributeError) as error:
        problems = [f"the scores or the baseline are incomplete ({error!r})"]
    except ValueError as error:
        problems = [str(error)]

    evaluation["gate"] = {"result": FAILED if problems else PASSED, "problems": problems}
    return evaluation


def _critical_classes(report: dict, baseline: dict, thresholds: dict) -> dict:
    if "critical_classes" not in thresholds:
        return {}
    results = evaluate_class_quality(
        report["classes"], baseline["classes"], thresholds["critical_classes"]
    )
    return {
        name: {
            "support": report["classes"].get(name, {}).get("support", 0),
            "recall": _recall(report, name),
            "baseline_recall": _recall(baseline, name),
            "status": result.status.value,
        }
        for name, result in results.items()
    }


def _recall(report: dict, name: str) -> float | None:
    value = report["classes"].get(name, {}).get("recall")
    return value if _is_score(value) else None


def _is_score(value: object) -> bool:
    return isinstance(value, int | float) and math.isfinite(value) and 0 <= value <= 1

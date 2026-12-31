"""Decide whether a model's scores are acceptable compared with a baseline."""
import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

ROUNDING_DIGITS = 6  # 0.50 - 0.48 is slightly more than 0.02 in floating point


class ClassStatus(Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    NOT_ENOUGH_DATA = "NOT ENOUGH DATA"


@dataclass(frozen=True)
class ClassResult:
    status: ClassStatus
    problems: tuple[str, ...] = ()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")


def find_regressions(
    current: dict[str, float],
    baseline: dict[str, float],
    max_drop: dict[str, float],
) -> list[str]:
    """
    List metrics that fell below the baseline by more than the allowed drop.

    Only metrics in max_drop are checked. A drop equal to the limit passes.

    Args:
        current: Scores of the model being checked.
        baseline: Accepted scores.
        max_drop: Largest allowed drop for each metric.

    Returns:
        One message per failed metric, or an empty list if all pass.

    Raises:
        ValueError: If there is nothing to check, or a limit or a baseline score
            is unusable.
    """
    if not max_drop:
        raise ValueError("No metrics to check")

    failures = []
    for name, limit in max_drop.items():
        if not (math.isfinite(limit) and limit >= 0):
            raise ValueError(f"{name}: max drop must be non-negative, got {limit}")

        expected = baseline.get(name, math.nan)
        if not 0 <= expected <= 1:
            raise ValueError(f"{name}: baseline must be in [0, 1], got {expected}")

        actual = current.get(name, math.nan)
        if not 0 <= actual <= 1:
            failures.append(f"{name}: missing or invalid score ({actual})")
            continue

        drop = round(expected - actual, ROUNDING_DIGITS)
        if drop > limit:
            failures.append(
                f"{name}: {actual:.4f} is {drop:.4f} below baseline "
                f"{expected:.4f} (allowed {limit:.4f})"
            )

    return failures


def evaluate_class_quality(
    current: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
    config: dict,
) -> dict[str, ClassResult]:
    """
    Judge each critical class on its own.

    A class must reach its minimum recall and must not drop too far below the
    baseline. With too few labelled objects, one object changes the score so
    much that the class is reported as not judged, instead of passed or failed.

    Args:
        current: Class scores of the model being checked.
        baseline: Accepted class scores.
        config: min_support, max_drop for each metric, and min_recall for each
            critical class.

    Raises:
        ValueError: If a limit or a baseline score is missing or unusable.
    """
    if config["min_support"] < 1:
        raise ValueError(f"min_support must be positive, got {config['min_support']}")
    if not config["min_recall"]:
        raise ValueError("No critical classes to check")

    results = {}
    for name, min_recall in config["min_recall"].items():
        if not 0 <= min_recall <= 1:
            raise ValueError(f"{name}: min recall must be in [0, 1], got {min_recall}")

        if name in baseline and name not in current:
            results[name] = ClassResult(
                ClassStatus.FAILED, (f"{name}: missing from the results",)
            )
            continue

        support = current.get(name, {}).get("support", 0)
        if support < config["min_support"]:
            message = (
                f"{name}: {support} labelled objects, needs {config['min_support']}"
            )
            results[name] = ClassResult(ClassStatus.NOT_ENOUGH_DATA, (message,))
            continue

        if name not in baseline:
            raise ValueError(f"{name}: no baseline; create a new baseline")

        problems = [
            f"{name} {problem}"
            for problem in find_regressions(
                current[name], baseline[name], config["max_drop"]
            )
        ]
        recall = current[name].get("recall", math.nan)
        if recall < min_recall:
            problems.append(
                f"{name} recall: {recall:.4f} is below the minimum {min_recall:.4f}"
            )
        status = ClassStatus.FAILED if problems else ClassStatus.PASSED
        results[name] = ClassResult(status, tuple(problems))

    return results


def check_scenarios(report: dict, baseline: dict, config: dict) -> dict[str, list[str]]:
    """
    Compare the scores of each scenario with the baseline.

    Args:
        report: Scenario report of the model being checked.
        baseline: Accepted scenario report.
        config: max_drop of the recall, and max_false_positives for scenarios
            without objects.

    Returns:
        The problems of each scenario. All lists are empty if all pass.

    Raises:
        ValueError: If the two reports are for different files or settings.
    """
    for key in ("dataset_fingerprint", "settings"):
        if report[key] != baseline[key]:
            raise ValueError(
                f"{key} differs from the scenario baseline, so scores are not comparable"
            )

    problems = {}
    for name, accepted in baseline["scenarios"].items():
        current = report["scenarios"][name]
        if name in config["max_false_positives"]:
            count, limit = current["false_positives"], config["max_false_positives"][name]
            problems[name] = (
                [f"{count} false positives (allowed {limit})"] if count > limit else []
            )
        else:
            recall = current["recall"]
            problems[name] = find_regressions(
                {"recall": math.nan if recall is None else recall},
                accepted,
                {"recall": config["max_drop"]},
            )
    return problems


def check_quality(report: dict, baseline: dict, thresholds: dict) -> list[str]:
    """
    Compare an evaluation report with a baseline from the same dataset.

    Minimum scores and critical classes are checked too if the thresholds define
    them. Unlike the baseline, a minimum never moves with the model. Classes with
    too few objects are not failures; evaluate_class_quality reports them.

    Raises:
        ValueError: If the reports come from different datasets or versions.
    """
    if report["dataset"] != baseline["dataset"]:
        raise ValueError(
            f"Cannot compare {report['dataset']} with {baseline['dataset']}"
        )
    version_change = _find_version_change(report, baseline)
    if version_change:
        raise ValueError(f"{version_change}; create a new baseline")

    failures = find_regressions(
        report["metrics"], baseline["metrics"], thresholds["max_drop"]
    )
    for name, minimum in thresholds.get("min_score", {}).items():
        actual = report["metrics"].get(name, math.nan)
        if not actual >= minimum:
            failures.append(f"{name}: {actual:.4f} is below the minimum {minimum:.4f}")

    if "critical_classes" in thresholds:
        class_results = evaluate_class_quality(
            report["classes"], baseline.get("classes", {}), thresholds["critical_classes"]
        )
        for result in class_results.values():
            if result.status is ClassStatus.FAILED:
                failures += result.problems
    return failures


def _find_version_change(report: dict, baseline: dict) -> str | None:
    new, old = report.get("dataset_version"), baseline.get("dataset_version")
    if new != old:
        change = f"changed from version {old} to {new}"
    elif report.get("dataset_fingerprint") != baseline.get("dataset_fingerprint"):
        change = "has different files than the baseline"
    else:
        return None
    return f"{report['dataset']} {change}, so scores are not comparable"


def save_baseline(
    path: Path, report: dict, thresholds: dict, reason: str | None = None
) -> list[str]:
    """
    Store a report as the new baseline, unless it lowers a gated metric.

    Repeated small drops would each pass the gate but add up, so any drop needs
    a reason, which is stored with the baseline. A new dataset version needs one
    too, because a drop could not be noticed.

    Returns:
        The problems that need a reason if the baseline was not saved, or an
        empty list if it was.

    Raises:
        ValueError: If a new score is unusable or the dataset differs.
    """
    reason = (reason or "").strip()
    no_drop = {**thresholds, "max_drop": dict.fromkeys(thresholds["max_drop"], 0)}
    if "critical_classes" in thresholds:
        config = thresholds["critical_classes"]
        no_drop["critical_classes"] = {
            **config, "max_drop": dict.fromkeys(config["max_drop"], 0)
        }

    check_quality(report, report, no_drop)  # rejects missing or invalid scores
    if path.exists():
        baseline = load_json(path)
        version_change = None
        if report["dataset"] == baseline["dataset"]:
            version_change = _find_version_change(report, baseline)
        problems = (
            [version_change]
            if version_change
            else check_quality(report, baseline, no_drop)
        )
        if problems and not reason:
            return problems

    save_json(path, {**report, "reason": reason} if reason else report)
    return []

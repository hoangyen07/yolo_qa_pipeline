"""Decide whether a model's scores are acceptable compared with a baseline."""
import json
import math
from pathlib import Path

ROUNDING_DIGITS = 6  # 0.50 - 0.48 is slightly more than 0.02 in floating point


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


def check_quality(report: dict, baseline: dict, thresholds: dict) -> list[str]:
    """
    Compare an evaluation report with a baseline from the same dataset.

    Raises:
        ValueError: If the reports come from different datasets.
    """
    if report["dataset"] != baseline["dataset"]:
        raise ValueError(
            f"Cannot compare {report['dataset']} with {baseline['dataset']}"
        )

    return find_regressions(
        report["metrics"], baseline["metrics"], thresholds["max_drop"]
    )


def save_baseline(
    path: Path, report: dict, thresholds: dict, reason: str | None = None
) -> list[str]:
    """
    Store a report as the new baseline, unless it lowers a gated metric.

    Repeated small drops would each pass the gate but add up, so any drop needs
    a reason, which is stored with the baseline.

    Returns:
        One message per lowered metric if the baseline was not saved, or an
        empty list if it was.

    Raises:
        ValueError: If a new score is unusable or the dataset differs.
    """
    reason = (reason or "").strip()
    no_drop = {"max_drop": dict.fromkeys(thresholds["max_drop"], 0)}

    check_quality(report, report, no_drop)  # rejects missing or invalid scores
    if path.exists():
        drops = check_quality(report, load_json(path), no_drop)
        if drops and not reason:
            return drops

    save_json(path, {**report, "reason": reason} if reason else report)
    return []

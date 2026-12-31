"""Build a Markdown summary of a test run, for people reviewing a pull request."""
import xml.etree.ElementTree as ET
from pathlib import Path

from src.quality_gate import check_quality, evaluate_class_quality

MAX_FAILED_TESTS = 20


def read_test_results(path: Path) -> tuple[dict[str, int], list[str]]:
    """Return the number of tests by outcome, and the names of failed tests."""
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    failed = []
    for case in ET.parse(path).iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            counts["failed"] += 1
            failed.append(f"{case.get('classname')}::{case.get('name')}")
        elif case.find("skipped") is not None:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
    return counts, failed


def build_summary(
    suite: str,
    passed: bool,
    tests: tuple[dict[str, int], list[str]] | None,
    evaluations: list[tuple[dict, dict]],
    thresholds: dict,
) -> str:
    """
    Args:
        suite: Name of the test suite.
        passed: Whether the test run as a whole succeeded.
        tests: The value returned by read_test_results, or None without a report.
        evaluations: A (report, baseline) pair for each evaluated dataset.
        thresholds: Contents of configs/quality_thresholds.json.
    """
    lines = [f"## {'✅ Passed' if passed else '❌ Failed'}: {suite} suite", ""]

    if tests is None:
        lines += ["The tests did not produce a report.", ""]
    else:
        counts, failed = tests
        lines += [", ".join(f"{n} {outcome}" for outcome, n in counts.items()), ""]
        if failed:
            shown = failed[:MAX_FAILED_TESTS]
            if len(failed) > len(shown):
                shown.append(f"... and {len(failed) - len(shown)} more")
            lines += ["**Failed tests**", "", "```text", *shown, "```", ""]

    if not evaluations:
        lines += ["No accuracy scores were produced.", ""]
    for report, baseline in evaluations:
        lines += _describe_evaluation(report, baseline, thresholds)
    return "\n".join(lines)


def _describe_evaluation(report: dict, baseline: dict, thresholds: dict) -> list[str]:
    lines = [f"### Accuracy: {report['dataset']}", ""]
    changed = [
        f"`{name}` is {value}, the baseline used {baseline['settings'].get(name)}"
        for name, value in report["settings"].items()
        if value != baseline["settings"].get(name)
    ]
    if changed:
        lines += [f"⚠️ Settings differ: {'; '.join(changed)}", ""]

    try:
        problems = check_quality(report, baseline, thresholds)
    except ValueError as error:
        return [*lines, f"❌ Not compared: {error}", ""]

    max_drop = thresholds["max_drop"]
    minimum = thresholds.get("min_score", {})
    lines += [
        "| Metric | Baseline | Current | Change | Allowed drop | Minimum |",
        "|---|---|---|---|---|---|",
    ]
    for name, expected in baseline["metrics"].items():
        actual = report["metrics"][name]
        lines.append(
            f"| {name} | {expected:.4f} | {actual:.4f} | {actual - expected:+.4f} "
            f"| {max_drop.get(name, 'not gated')} | {minimum.get(name, '')} |"
        )

    if "critical_classes" in thresholds:
        results = evaluate_class_quality(
            report["classes"], baseline["classes"], thresholds["critical_classes"]
        )
        lines += [
            "",
            "| Critical class | Objects | Baseline recall | Current recall | Status |",
            "|---|---|---|---|---|",
        ]
        for name, result in results.items():
            current = report["classes"].get(name, {})
            lines.append(
                f"| {name} | {current.get('support', 0)} "
                f"| {_recall(baseline['classes'].get(name))} | {_recall(current)} "
                f"| {result.status.value} |"
            )

    lines.append("")
    if problems:
        lines += ["**Problems**", "", *(f"- ❌ {problem}" for problem in problems), ""]
    return lines


def _recall(scores: dict | None) -> str:
    return f"{scores['recall']:.4f}" if scores else "none"

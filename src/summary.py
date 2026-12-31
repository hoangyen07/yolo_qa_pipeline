"""Turn a quality report into Markdown for people reviewing a pull request."""

MAX_FAILED_TESTS = 20
PARTIAL_NOTE = "Only some tests were selected, so accuracy may not have been checked."


def build_summary(report: dict) -> str:
    """Describe the value returned by build_quality_report."""
    passed = report["gate"]["result"] == "PASSED"
    lines = [f"## {'✅ Passed' if passed else '❌ Failed'}: {report['suite']} suite", ""]

    if report["partial"]:
        lines += [f"⚠️ {PARTIAL_NOTE}", ""]

    tests = report["tests"]
    if tests:
        counts = [f"{tests[outcome]} {outcome}" for outcome in ("passed", "failed", "skipped")]
        lines += [", ".join(counts), ""]

    if report["gate"]["problems"]:
        problems = [f"- ❌ {problem}" for problem in report["gate"]["problems"]]
        lines += ["**Problems**", "", *problems, ""]

    if tests and tests["failed_names"]:
        shown = tests["failed_names"][:MAX_FAILED_TESTS]
        hidden = len(tests["failed_names"]) - len(shown)
        if hidden:
            shown = [*shown, f"... and {hidden} more"]
        lines += ["**Failed tests**", "", "```text", *shown, "```", ""]

    for evaluation in report["evaluations"]:
        lines += _describe_evaluation(evaluation, report["thresholds"])
    if report.get("scenarios"):
        lines += _describe_scenarios(report["scenarios"])
    return "\n".join(lines)


def _describe_scenarios(scenarios: dict) -> list[str]:
    if "scores" not in scenarios:  # the scores were unusable; see the problems
        return []
    lines = [
        "### Critical scenarios: golden",
        "",
        "| Scenario | Images | Objects | Baseline recall | Current recall "
        "| False positives | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, scores in scenarios["scores"].items():
        lines.append(
            f"| {name} | {scores['images']} | {scores['objects']} "
            f"| {_score(scores['baseline_recall'])} | {_score(scores['recall'])} "
            f"| {scores['false_positives']} | {scores['status']} |"
        )
    return [*lines, ""]


def _describe_evaluation(evaluation: dict, thresholds: dict) -> list[str]:
    if "metrics" not in evaluation:  # the scores were unusable; see the problems
        return []

    baseline = evaluation["baseline"]
    lines = [f"### Accuracy: {evaluation['dataset']}", ""]
    changed = [
        f"`{name}` is {value}, the baseline used {baseline['settings'].get(name)}"
        for name, value in evaluation["settings"].items()
        if value != baseline["settings"].get(name)
    ]
    if changed:
        lines += [f"⚠️ Settings differ: {'; '.join(changed)}", ""]

    lines += [
        "| Metric | Baseline | Current | Change | Allowed drop | Minimum |",
        "|---|---|---|---|---|---|",
    ]
    for name, expected in baseline["metrics"].items():
        actual = evaluation["metrics"].get(name)
        change = "" if actual is None else f"{actual - expected:+.4f}"
        lines.append(
            f"| {name} | {expected:.4f} | {_score(actual)} | {change} "
            f"| {thresholds['max_drop'].get(name, 'not gated')} "
            f"| {thresholds.get('min_score', {}).get(name, '')} |"
        )

    if evaluation["critical_classes"]:
        lines += [
            "",
            "| Critical class | Objects | Baseline recall | Current recall | Status |",
            "|---|---|---|---|---|",
        ]
        for name, result in evaluation["critical_classes"].items():
            lines.append(
                f"| {name} | {result['support']} | {_score(result['baseline_recall'])} "
                f"| {_score(result['recall'])} | {result['status']} |"
            )
    return [*lines, ""]


def _score(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"

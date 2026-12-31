"""Choose how much to test from the files that a pull request changes.

Smoke is enough only if every changed file is known to be low risk. Any other
file, including new ones, needs the full suite.
"""
from collections.abc import Iterable
from fnmatch import fnmatchcase

# Cannot change the accuracy, or are fully tested by the smoke suite. A * also
# matches folders.
LOW_RISK = {
    "*.md": "documentation",
    "docs/*": "documentation",
    ".gitignore": "not used by the tests",
    "tests/unit/*": "runs in smoke",
    "tests/data/*": "runs in smoke",
    "tests/functional/*": "runs in smoke",
    "tests/perf/*": "runs in nightly",
    "configs/performance_thresholds*.json": "speed limits, used in nightly",
    "src/benchmark.py": "speed measurement",
    "src/resource_monitor.py": "speed measurement",
    "scripts/benchmark_model.py": "speed measurement",
    "scripts/performance_experiment.py": "speed measurement",
}


def select_suite(paths: Iterable[str]) -> tuple[str, list[str]]:
    """
    Args:
        paths: Changed files, relative to the repository root.

    Returns:
        "smoke" or "full", and the files that made the full suite necessary.
    """
    paths = [path.strip() for path in paths if path.strip()]
    if not paths:
        return "full", ["no changed files found"]
    risky = [path for path in paths if not _is_low_risk(path)]
    return ("full" if risky else "smoke"), risky


def _is_low_risk(path: str) -> bool:
    return any(fnmatchcase(path, pattern) for pattern in LOW_RISK)

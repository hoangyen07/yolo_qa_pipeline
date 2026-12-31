from src.paths import PROJECT_ROOT
from src.quality_gate import load_json


def test_every_environment_checks_the_same_metrics():
    """Only the values may differ, so no environment silently skips a check."""
    paths = sorted((PROJECT_ROOT / "configs").glob("performance_thresholds*.json"))
    checks = [
        {suite: set(config["limits"]) for suite, config in load_json(path).items()}
        for path in paths
    ]

    assert len(paths) == 2
    assert all(check == checks[0] for check in checks)

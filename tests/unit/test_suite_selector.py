import pytest

from src.paths import PROJECT_ROOT
from src.suite_selector import LOW_RISK, select_suite


@pytest.mark.parametrize("path", [
    "README.md",
    "docs/images/chart.png",
    "assets/datasets/golden/DATASET.md",
    "tests/unit/test_iou.py",
    "src/benchmark.py",
    "configs/performance_thresholds_docker.json",
])
def test_low_risk_file_needs_only_smoke(path):
    assert select_suite([path]) == ("smoke", [])


@pytest.mark.parametrize("path", [
    "src/inference.py",
    "src/matching.py",
    "scripts/evaluate_model.py",
    "requirements.txt",
    "Dockerfile",
    "conftest.py",
    "pytest.ini",
    "run_tests.sh",
    "configs/quality_thresholds.json",
    "baselines/yolo26n_golden.json",
    "assets/assets_manifest.json",
    "assets/datasets/golden/labels/000000000009.txt",
    "tests/regression/conftest.py",
    "tests/integrations/test_model_evaluation.py",
    ".github/workflows/pr-quality-gate.yml",
    "src/suite_selector.py",
])
def test_file_that_can_change_accuracy_needs_full(path):
    assert select_suite([path]) == ("full", [path])


def test_unknown_file_needs_full():
    assert select_suite(["src/brand_new.py"])[0] == "full"


def test_one_risky_file_is_enough():
    assert select_suite(["README.md\n", "src/labels.py\n", "docs/ci.md\n"]) == (
        "full", ["src/labels.py"],
    )


@pytest.mark.parametrize("paths", [[], [""], ["\n"]])
def test_no_files_needs_full(paths):
    """An empty list more likely means that git failed than that nothing changed."""
    assert select_suite(paths)[0] == "full"


@pytest.mark.parametrize(
    "pattern", [p for p in LOW_RISK if p.startswith(("src/", "scripts/", "configs/", "tests/"))]
)
def test_rules_still_match_a_file(pattern):
    assert list(PROJECT_ROOT.glob(pattern))

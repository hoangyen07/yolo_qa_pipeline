"""Difficult situations of the golden set must not get worse, one by one."""
import os
from pathlib import Path

import pytest

from scripts.evaluate_scenarios import build_scenario_report
from src.evaluation import load_samples
from src.paths import GOLDEN_DIR, SCENARIO_BASELINE_PATH
from src.quality_gate import check_scenarios, load_json, save_json
from src.scenarios import SCENARIOS

pytestmark = [pytest.mark.full, pytest.mark.regression, pytest.mark.critical]

MIN_OBJECTS = 50  # with fewer, one object changes the recall by more than 0.02


@pytest.fixture(scope="module")
def baseline():
    return load_json(SCENARIO_BASELINE_PATH)


@pytest.fixture(scope="module")
def report(golden_samples):
    result = build_scenario_report(golden_samples)
    if "REPORT_DIR" in os.environ:  # set by run_tests.sh, used for summary.md
        save_json(Path(os.environ["REPORT_DIR"]) / "scenarios-golden.json", result)
    return result


@pytest.fixture(scope="module")
def degraded_report(model):
    """Scores made worse on purpose with a much smaller input size."""
    return build_scenario_report(load_samples(model, GOLDEN_DIR, imgsz=160), imgsz=160)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_golden_set_covers_the_scenario(report, scenario):
    scores = report["scenarios"][scenario]

    assert scores["images"] >= 2
    assert scenario == "background" or scores["objects"] >= MIN_OBJECTS


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenario_has_not_regressed(report, baseline, thresholds, scenario):
    assert check_scenarios(report, baseline, thresholds["scenarios"])[scenario] == []


@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if s != "background"])
def test_gate_detects_a_degraded_model(degraded_report, baseline, thresholds, scenario):
    assert check_scenarios(degraded_report, baseline, thresholds["scenarios"])[scenario]

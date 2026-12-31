"""Project file locations. They do not depend on the current folder."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "yolo26n.pt"
GOLDEN_DIR = PROJECT_ROOT / "assets" / "datasets" / "golden"
ASSETS_MANIFEST_PATH = PROJECT_ROOT / "assets" / "assets_manifest.json"
SAMPLE_IMAGE = PROJECT_ROOT / "assets" / "datasets" / "samples" / "bus.jpg"

BASELINE_DIR = PROJECT_ROOT / "baselines"
SCENARIO_BASELINE_PATH = BASELINE_DIR / "yolo26n_golden_scenarios.json"
THRESHOLDS_PATH = PROJECT_ROOT / "configs" / "quality_thresholds.json"
# Speed depends on the machine, so each environment can point to its own limits
PERFORMANCE_PATH = PROJECT_ROOT / os.environ.get(
    "PERFORMANCE_CONFIG", "configs/performance_thresholds.json"
)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

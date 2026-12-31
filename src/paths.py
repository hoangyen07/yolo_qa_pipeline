"""Project file locations. They do not depend on the current folder."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "yolo26n.pt"
MODEL_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
GOLDEN_DIR = PROJECT_ROOT / "assets" / "datasets" / "golden"
SAMPLE_IMAGE = PROJECT_ROOT / "assets" / "datasets" / "samples" / "bus.jpg"

BASELINE_DIR = PROJECT_ROOT / "baselines"
THRESHOLDS_PATH = PROJECT_ROOT / "configs" / "quality_thresholds.json"
# Speed depends on the machine, so each environment can point to its own limits
PERFORMANCE_PATH = PROJECT_ROOT / os.environ.get(
    "PERFORMANCE_CONFIG", "configs/performance_thresholds.json"
)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

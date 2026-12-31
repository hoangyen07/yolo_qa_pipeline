"""Project file locations. They do not depend on the current folder."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "yolo26n.pt"
GOLDEN_DIR = PROJECT_ROOT / "assets" / "datasets" / "golden"
SAMPLE_IMAGE = PROJECT_ROOT / "assets" / "datasets" / "samples" / "bus.jpg"

BASELINE_DIR = PROJECT_ROOT / "baselines"
THRESHOLDS_PATH = PROJECT_ROOT / "configs" / "quality_thresholds.json"
PERFORMANCE_PATH = PROJECT_ROOT / "configs" / "performance_thresholds.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

from pathlib import Path

from ultralytics import YOLO

from src.artifacts import verify_checksum
from src.paths import ASSETS_MANIFEST_PATH, MODEL_PATH
from src.quality_gate import load_json


def load_model(model_path: str | Path, sha256: str | None = None) -> YOLO:
    """
    Load model weights from a local file.

    Args:
        model_path: Path of the weights.
        sha256: If given, refuse weights with another checksum.

    Raises:
        FileNotFoundError: If the file is missing. Without this check,
            Ultralytics would silently download weights with the same name.
        ArtifactError: If the checksum is not the expected one.
    """
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}; run: python -m scripts.prepare_model"
        )
    if sha256 is not None:
        verify_checksum(Path(model_path), sha256)
    return YOLO(str(model_path))


def load_project_model() -> YOLO:
    """Load the model that the baselines belong to, after verifying its checksum."""
    return load_model(MODEL_PATH, load_json(ASSETS_MANIFEST_PATH)["model"]["sha256"])


def predict(
    model: YOLO,
    image_path: str,
    conf: float = 0.25,
    imgsz: int = 640,
):
    return model.predict(
        source=image_path,
        device="cpu",
        conf=conf,
        imgsz=imgsz,
        verbose=False,
    )
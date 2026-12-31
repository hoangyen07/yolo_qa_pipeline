from pathlib import Path

from ultralytics import YOLO


def load_model(model_path: str | Path) -> YOLO:
    """
    Load model weights from a local file.

    Raises:
        FileNotFoundError: If the file is missing. Without this check,
            Ultralytics would silently download weights with the same name.
    """
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}; run: python -m scripts.prepare_model"
        )
    return YOLO(str(model_path))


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
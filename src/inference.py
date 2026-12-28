from ultralytics import YOLO


def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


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
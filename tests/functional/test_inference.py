import pytest, torch

from ultralytics import YOLO

from src.inference import load_model, predict
from src.paths import SAMPLE_IMAGE



@pytest.mark.smoke
@pytest.mark.functional
def test_model_loads_successfully(model):
    assert model is not None
    assert isinstance(model, YOLO)
    assert model.task == 'detect', (
        f"Expected detection model, got {model.task}"
    )
    assert isinstance(model.names, dict)
    assert len(model.names) == 80
    # print(model.names)
    expected_names = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'}
    assert model.names == expected_names


@pytest.mark.smoke
@pytest.mark.functional
def test_inference_returns_result(prediction):
    assert prediction is not None, "Model returned no prediction"
    assert len(prediction) == 1, (
        f"Expected 1 image result, got {len(prediction)}"
    )

    boxes = prediction[0].boxes
    assert boxes is not None, "Result has no boxes"
    assert len(boxes) > 0, "Expected at least 1 detection, got 0"


@pytest.mark.functional
def test_bbox_output_shape(prediction):
    result = prediction[0]
    boxes = result.boxes.xyxy
    confidence = result.boxes.conf
    class_ids = result.boxes.cls
    count = len(result.boxes)

    assert boxes.ndim == 2, f"Expected 2D Tensor, got {boxes.ndim}D"
    assert boxes.shape[1] == 4, f"Expected 4 coordinates, got {boxes.shape[1]}"
    assert boxes.shape[0] == count, f"Expected {count} boxes, got {boxes.shape[0]}"
    assert len(confidence) == count, f"Expected {count} scores, got {len(confidence)}"
    assert len(class_ids) == count, f"Expected {count} class IDs, got {len(class_ids)}"
    
    
@pytest.mark.functional
def test_confidence_range(prediction):
    confidence = prediction[0].boxes.conf
    min_val = 0.0
    max_val = 1.0
    
    mask = (confidence >= min_val) & (confidence <= max_val)
    invalid_confidence = confidence[~mask]
    
    assert mask.all(), f"Confidence out of range[{min_val}, {max_val}]: {invalid_confidence.tolist()}"
    

@pytest.mark.functional
def test_bbox_coordinates_are_valid(prediction):
    result = prediction[0]

    height, width = result.orig_shape
    boxes = result.boxes.xyxy

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    valid_width = x2 > x1
    valid_height = y2 > y1
    valid_x = (x1 >= 0) & (x2 <= width)
    valid_y = (y1 >=0) & (y2 <= height)
    valid_boxes = valid_width & valid_height & valid_x & valid_y

    invalid_boxes = boxes[~valid_boxes]
    assert valid_boxes.all(), f"Box invalid is: , {invalid_boxes.tolist()}"


@pytest.mark.functional
def test_class_ids_are_valid(prediction):
    result = prediction[0]
    class_ids = result.boxes.cls
    names = result.names

    is_integer = class_ids == class_ids.round()
    in_names = torch.tensor([int(i) in names for i in class_ids])
    valid_ids = is_integer & in_names
    invalid_ids = class_ids[~valid_ids]

    assert valid_ids.all(), f"Invalid class IDs: {invalid_ids.tolist()}"
    
    
@pytest.mark.functional
def test_invalid_image_path(model, tmp_path):
    image_path = tmp_path / "missing.jpg"

    assert not image_path.exists(), (
        f"Test precondition failed: {image_path} exists"
    )

    with pytest.raises(FileNotFoundError, match=r"missing\.jpg"):
        predict(model, str(image_path))


@pytest.mark.functional
def test_missing_model_raises_error(tmp_path):
    """The name is a real Ultralytics model, which must not be downloaded."""
    model_path = tmp_path / "yolo26n.pt"

    with pytest.raises(FileNotFoundError, match="prepare_model"):
        load_model(model_path)

    assert not model_path.exists()


@pytest.mark.functional
@pytest.mark.parametrize("threshold", [0.1, 0.25, 0.5, 0.8])
def test_confidence_threshold(model, threshold):

    result = predict(model, str(SAMPLE_IMAGE), conf=threshold)[0]
    confidence = result.boxes.conf
    assert len(confidence) > 0, f"No detections at threshold {threshold}"

    mask = confidence >= threshold
    invalid_confidence = confidence[~mask]

    assert mask.all(), f"Scores below {threshold}: {invalid_confidence.tolist()}"
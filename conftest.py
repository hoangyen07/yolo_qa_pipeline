import logging

import pytest

from src.inference import load_model, predict

logger = logging.getLogger(__name__)

MODEL_PATH = "assets/models/yolo26n.pt"
IMAGE_PATH = "assets/datasets/samples/bus.jpg"

@pytest.fixture(scope='session')
def model():
    logger.info("Loading model: %s", MODEL_PATH)
    return load_model(MODEL_PATH)

@pytest.fixture(scope="module")
def prediction(model):
    result = predict(model, IMAGE_PATH)
    logger.info("%s: %d detections", IMAGE_PATH, len(result[0].boxes))
    return result

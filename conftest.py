import pytest

from src.inference import load_model, predict

MODEL_PATH = "assets/models/yolo26n.pt"
IMAGE_PATH = "assets/datasets/samples/bus.jpg"

@pytest.fixture(scope='session')
def model():
    return load_model(MODEL_PATH)
    
@pytest.fixture(scope="module")
def prediction(model):
    return predict(model, IMAGE_PATH)
import logging

import pytest

from src.inference import load_project_model, predict
from src.paths import MODEL_PATH, SAMPLE_IMAGE

logger = logging.getLogger(__name__)

@pytest.fixture(scope='session')
def model():
    logger.info("Loading model: %s", MODEL_PATH)
    return load_project_model()

@pytest.fixture(scope="module")
def prediction(model):
    result = predict(model, str(SAMPLE_IMAGE))
    logger.info("%s: %d detections", SAMPLE_IMAGE, len(result[0].boxes))
    return result

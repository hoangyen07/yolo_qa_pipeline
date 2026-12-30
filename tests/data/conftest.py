import pytest


@pytest.fixture(scope="session")
def model():
    pytest.fail("Data tests must not load the YOLO model")

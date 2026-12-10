import pytest

from brain.config import load_config


@pytest.fixture
def cfg():
    return load_config("configs/tiny.yaml")

import json
from pathlib import Path

import pytest
import torch

from gmdfm import GMDFM

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def model():
    return GMDFM()


@pytest.fixture
def example():
    def load(name):
        return json.loads((EXAMPLES / (name + ".json")).read_text(encoding="utf-8"))

    return load

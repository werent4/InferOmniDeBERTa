import logging

import numpy as np
import pytest

import inferomnideberta as omni
from conftest import DEVICE

def test_wrong_sampling_rate(embedder):
    with pytest.raises(ValueError, match="16000"):
        embedder.embed((np.zeros(8000, dtype=np.float32), 8000))


def test_unsupported_task(embedder, cats):
    assert embedder.supports("embed") and not embedder.supports("describe")
    with pytest.raises(RuntimeError):
        embedder.describe(cats)


def test_missing_file():
    with pytest.raises(RuntimeError, match="not found"):
        omni.Model("no_such_model.gguf")


def test_unknown_device(embedder_path):
    with pytest.raises(ValueError, match="device"):
        omni.Model(embedder_path, device="tpu")


def test_log_to_logging(embedder_path, caplog):
    with caplog.at_level(logging.INFO, logger="inferomnideberta"):
        omni.Model(embedder_path, device=DEVICE)
    assert any("Weights: loaded" in record.getMessage() for record in caplog.records)

import numpy as np
import pytest

import inferomnideberta as omni
from conftest import ASSETS, DEVICE, GOLDEN

MAX_ABS = 1e-6
MIN_COSINE = 0.99999


def sample(parts: list) -> list:
    out = []
    for part in parts:
        if isinstance(part, str):
            out.append(part)
        elif "image" in part:
            out.append(omni.load_image(ASSETS / part["image"]))
        else:
            out.append(omni.load_wav(ASSETS / part["audio"]))
    return out


def check(got: np.ndarray, key: str):
    want = np.array(GOLDEN["embeddings"][key], dtype=np.float32)
    cosine = float(got @ want / (np.linalg.norm(got) * np.linalg.norm(want)))
    max_abs = float(np.abs(got - want).max())
    message = f"{key}: max abs {max_abs:.2e}, cosine {cosine:.8f}"
    if DEVICE == "cuda":
        assert cosine >= MIN_COSINE, message
    else:
        assert max_abs < MAX_ABS, message


@pytest.mark.parametrize("key", list(GOLDEN["inputs"]))
def test_golden(embedder, key):
    check(embedder.embed(sample(GOLDEN["inputs"][key])), key)


def test_golden_batch(embedder):
    # padded to the longest input
    keys = list(GOLDEN["inputs"])
    batch = embedder.embed_batch([sample(GOLDEN["inputs"][key]) for key in keys])
    for key, row in zip(keys, batch):
        check(row, key)

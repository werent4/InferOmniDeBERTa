import logging

import numpy as np
import pytest

import inferomnideberta as omni
from conftest import DEVICE

QUERY = "task: search result | query: "
DOC = "title: none | text: "


def test_shape_and_norm(embedder):
    e = embedder.embed("two cats on a blanket")
    assert e.dtype == np.float32 and e.ndim == 1
    assert np.linalg.norm(e) == pytest.approx(1.0, abs=1e-4)


def test_single_equals_batch(embedder, cats, speech):
    samples = ["two cats on a blanket", cats, speech]
    batch = embedder.embed_batch(samples)
    assert batch.shape == (3, embedder.embed("x").shape[0])
    # padded in the batch: with quantized weights the numbers move slightly, the direction stays
    for sample, row in zip(samples, batch):
        assert embedder.embed(sample) @ row > 0.999


def test_mixed_sample(embedder, cats, speech):
    e = embedder.embed(["Look at this", cats, "and listen to this", speech])
    assert np.linalg.norm(e) == pytest.approx(1.0, abs=1e-4)


def test_search(embedder, cats, speech):
    q_cats, q_speech, q_council = embedder.embed_batch(
        [QUERY + "cats on a blanket", QUERY + "a man giving a speech", QUERY + "a city council meeting"])
    d_cats, d_speech, d_bus = embedder.embed_batch(
        [cats, speech, DOC + "The council voted to add three new bus lines."])
    assert q_cats @ d_cats > max(q_cats @ d_speech, q_cats @ d_bus)
    assert q_speech @ d_speech > q_speech @ d_cats
    assert q_council @ d_bus > max(q_council @ d_cats, q_council @ d_speech)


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

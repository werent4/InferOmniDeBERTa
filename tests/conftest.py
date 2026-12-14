# The tests run against the installed package. The models come from OMNI_TEST_EMBEDDER / OMNI_TEST_BASE (paths to
# .gguf files) or are downloaded from Hugging Face (q8_0). OMNI_TEST_DEVICE selects the device, cpu by default.
import os
from pathlib import Path

import pytest

import inferomnideberta as omni

ASSETS = Path(__file__).resolve().parents[1] / "examples" / "assets"
DEVICE = os.environ.get("OMNI_TEST_DEVICE", "cpu")


def _path(env: str, repo: str) -> str:
    path = os.environ.get(env)
    if path:
        return path
    from huggingface_hub import hf_hub_download
    name = repo.split("/")[-1]
    return hf_hub_download(repo, f"gguf/{name}-q8_0.gguf")


@pytest.fixture(scope="session")
def embedder_path() -> str:
    return _path("OMNI_TEST_EMBEDDER", "knowledgator/OmniDeBERTa-100M-A30M-Embedder")


@pytest.fixture(scope="session")
def embedder(embedder_path) -> omni.Model:
    return omni.Model(embedder_path, device=DEVICE)


@pytest.fixture(scope="session")
def base() -> omni.Model:
    return omni.Model(_path("OMNI_TEST_BASE", "knowledgator/OmniDeBERTa-300M-A115M-Base"), device=DEVICE)


@pytest.fixture(scope="session")
def cats():
    return omni.load_image(ASSETS / "cats.png")


@pytest.fixture(scope="session")
def speech():
    return omni.load_wav(ASSETS / "speech.wav")

import hashlib
import json
import os
from pathlib import Path

import pytest

import inferomnideberta as omni

collect_ignore = ["test_tasks.py"]

ASSETS = Path(__file__).resolve().parents[1] / "examples" / "assets"
DEVICE = os.environ.get("OMNI_TEST_DEVICE", "cpu")
GOLDEN = json.loads((Path(__file__).resolve().parent / "golden" / "OmniDeBERTa-100M-A30M-Embedder.json").read_text())


def _path(env: str, repo: str) -> str:
    path = os.environ.get(env)
    if path:
        return path
    from huggingface_hub import hf_hub_download
    name = repo.split("/")[-1]
    return hf_hub_download(repo, f"gguf/{name}-q8_0.gguf")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="session")
def embedder_path() -> str:
    version = GOLDEN["format_version"]
    if version < omni.FORMAT_VERSION:
        pytest.fail(f"the golden has the old format version {version}, the library reads {omni.FORMAT_VERSION}: "
                    "make it again with scripts/make_golden.py")
    if version > omni.FORMAT_VERSION:
        pytest.fail(f"the golden has format version {version}, newer than the library reads ({omni.FORMAT_VERSION})")
    path = os.environ.get("OMNI_TEST_EMBEDDER")
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(GOLDEN["repo"], GOLDEN["file"], revision=GOLDEN["revision"])
    if _sha256(path) != GOLDEN["sha256"]:
        pytest.fail(f"{path} is not the file of the golden ({GOLDEN['repo']}@{GOLDEN['revision']} {GOLDEN['file']})")
    return path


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

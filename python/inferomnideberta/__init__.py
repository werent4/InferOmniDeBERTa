"""OmniDeBERTa inference (ggml): embeddings, descriptions, transcripts, referring segmentation and masked words for
text, images and audio.

    import inferomnideberta as omni

    model = omni.Model.from_pretrained("knowledgator/OmniDeBERTa-300M-A115M-Base", ftype="q8_0")
    a = model.embed("two cats on a blanket")
    b = model.embed(omni.load_image("cats.png"))
    score = float(a @ b)

    caption = model.describe(omni.load_image("cats.png"))
    text = model.transcribe(omni.load_wav("speech.wav"))
    mask = model.segment(omni.load_image("cats.png"), "the cat on the left").mask
    words = model.fill_mask("Paris is the [MASK] of France.")[0]

A part of a sample is a text (str), an image (PIL image or uint8 array [height, width] or [height, width, channels])
or an audio clip ((waveform, sampling_rate), mono, at the rate of the model: 16 kHz for the released checkpoints).
A sample is a part or a list of parts in order (["Look at this", image]). The *_batch methods run several samples in
one forward pass. A Model is not thread-safe: calls from several threads run one at a time.

The messages of the library and of ggml go to the logger "inferomnideberta" (logging.basicConfig(level=logging.INFO)
to see them).
"""
import atexit
import ctypes
import logging
import os
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# Windows
if os.name == "nt" and os.environ.get("CUDA_PATH"):
    for _dir in ("bin", os.path.join("bin", "x64")):
        _path = os.path.join(os.environ["CUDA_PATH"], _dir)
        if os.path.isdir(_path):
            os.add_dll_directory(_path)


def _load_nvidia_libraries():
    try:
        import nvidia
    except ImportError:
        return
    libraries = (("cuda_runtime", ["libcudart.so.12"]), ("cublas", ["libcublasLt.so.12", "libcublas.so.12"]))
    for root in nvidia.__path__:
        for package, names in libraries:
            if os.name == "nt":
                path = os.path.join(root, package, "bin")
                if os.path.isdir(path):
                    os.add_dll_directory(path)
                continue

            # loaded by the full path: _core then finds them by name among the loaded libraries
            for name in names:
                path = os.path.join(root, package, "lib", name)
                if os.path.exists(path):
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


try:
    from . import _core
except ImportError:
    _load_nvidia_libraries()
    from . import _core

__version__ = _core.__version__
FORMAT_VERSION = _core.FORMAT_VERSION
__all__ = ["Model", "Segmentation", "Box", "Prediction", "load_image", "load_wav"]

logger = logging.getLogger(__name__)


class Box(NamedTuple):
    """A box in pixels of the input image: (x0, y0) top left, (x1, y1) bottom right."""
    x0: float
    y0: float
    x1: float
    y1: float
    score: float  # probability of the patch the box comes from


class Prediction(NamedTuple):
    """A word for a [MASK]."""
    token: str
    id: int
    score: float  # softmax probability


@dataclass
class Segmentation:
    """The image is split into grid x grid patches (the model sees it resized to a square)."""
    width: int  # of the input image
    height: int
    grid: int  # patches per side
    logits: np.ndarray  # float32 [grid, grid]
    mask: np.ndarray  # bool [grid, grid], logit > threshold
    boxes: list  # [Box], one per instance, best first; empty for the checkpoints without the box head

    def at(self, x: int, y: int) -> bool:
        """The mask at a pixel of the input image."""
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return False
        return bool(self.mask[y * self.grid // self.height, x * self.grid // self.width])


def load_image(path) -> np.ndarray:
    """PNG / JPEG -> uint8 array [height, width, channels]."""
    return _core.load_image(os.fspath(path))


def load_wav(path) -> tuple:
    """Mono 16-bit PCM WAV -> (float32 waveform, sampling_rate)."""
    return _core.load_wav(os.fspath(path))


def _image(image) -> np.ndarray:
    if type(image).__module__.startswith("PIL."):
        if image.mode not in ("L", "RGB", "RGBA"):
            alpha = "A" in image.getbands() or "transparency" in image.info
            image = image.convert("RGBA" if alpha else "RGB")
        image = np.asarray(image)
    if not isinstance(image, np.ndarray):
        raise TypeError(f"expected a PIL image or a numpy array, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise TypeError(f"expected an image of uint8 pixels, got {image.dtype}")
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim != 3:
        raise ValueError(f"expected an image [height, width] or [height, width, channels], got shape {image.shape}")
    return np.ascontiguousarray(image)


def _part(part):
    if isinstance(part, str):
        return part
    if isinstance(part, tuple):
        if len(part) != 2:
            raise TypeError("expected audio as (waveform, sampling_rate)")
        waveform = np.ascontiguousarray(part[0], dtype=np.float32)
        if waveform.ndim != 1:
            raise ValueError(f"expected a mono waveform [samples], got shape {waveform.shape}")
        return (waveform, int(part[1]))
    return _image(part)


def _sample(sample) -> list:
    if isinstance(sample, list):
        return [_part(part) for part in sample]
    return [_part(sample)]


def _segmentation(result) -> Segmentation:
    width, height, grid, logits, mask, boxes = result
    return Segmentation(width, height, grid, logits, mask, [Box(*box) for box in boxes])


def _predictions(masks) -> list:
    return [[Prediction(*word) for word in words] for words in masks]


class Model:
    """An OmniDeBERTa checkpoint (the .gguf file of scripts/convert.py)."""

    def __init__(self, path, device: str = "cpu", modalities=None, n_threads: int = 0):
        """device: "cpu", "cuda", "blas" or "metal" (all but cpu need the library built with them); modalities: the
        ones to load ("text", "image", "audio"), text always, None: all of the checkpoint; n_threads: CPU threads, 0:
        the ggml default."""
        self._model = _core.Model(os.fspath(path), device, list(modalities or []), n_threads)

    @classmethod
    def from_pretrained(cls, repo_id: str, ftype: str = "q8_0", device: str = "cpu", modalities=None,
                        n_threads: int = 0, **hub_kwargs) -> "Model":
        """Downloads gguf/<model>-<ftype>.gguf of a Hugging Face repo (ftype: "fp32", "fp16" or "q8_0") and loads it;
        hub_kwargs go to huggingface_hub.hf_hub_download (revision, cache_dir, token, ...)."""
        from huggingface_hub import hf_hub_download
        name = repo_id.rstrip("/").split("/")[-1]
        path = hf_hub_download(repo_id, f"gguf/{name}-{ftype}.gguf", **hub_kwargs)
        return cls(path, device=device, modalities=modalities, n_threads=n_threads)

    def embed(self, sample) -> np.ndarray:
        """L2-normalized embedding, float32 [dim] (every checkpoint)."""
        return self._model.embed(_sample(sample))

    def embed_batch(self, samples) -> np.ndarray:
        """float32 [n, dim]."""
        return self._model.embed_batch([_sample(sample) for sample in samples])

    def describe(self, sample) -> str:
        """Text of an image or an audio clip (the checkpoints with the LM head)."""
        return self._model.describe(_sample(sample))

    def describe_batch(self, samples) -> list:
        return self._model.describe_batch([_sample(sample) for sample in samples])

    def transcribe(self, sample) -> str:
        """Transcript of an audio clip (the checkpoints with the LM head)."""
        return self._model.transcribe(_sample(sample))

    def transcribe_batch(self, samples) -> list:
        return self._model.transcribe_batch([_sample(sample) for sample in samples])

    def segment(self, image, query: str, threshold: float = 0.0) -> Segmentation:
        """The patches of the image the query refers to (the checkpoints with the segmentation head);
        threshold: mask logit (0: probability 0.5)."""
        return _segmentation(self._model.segment(_image(image), query, threshold))

    def segment_batch(self, pairs, threshold: float = 0.0) -> list:
        """pairs: [(image, query)]."""
        samples = [[_image(image), query] for image, query in pairs]
        return [_segmentation(result) for result in self._model.segment_batch(samples, threshold)]

    def fill_mask(self, sample, top_k: int = 5) -> list:
        """The top_k words for every [MASK] of the sample, in order (the checkpoints with the LM head)."""
        return _predictions(self._model.fill_mask(_sample(sample), top_k))

    def fill_mask_batch(self, samples, top_k: int = 5) -> list:
        return [_predictions(masks) for masks in self._model.fill_mask_batch([_sample(s) for s in samples], top_k)]

    def supports(self, task: str) -> bool:
        """task: "embed", "describe", "transcribe" or "segment"."""
        return self._model.supports(task)

    def supports_fill_mask(self) -> bool:
        return self._model.supports_fill_mask()

    @property
    def ftype(self) -> str:
        """The type of the weights of the loaded file: "fp32", "fp16" or "q8_0"."""
        return self._model.ftype

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        """Token ids -> text."""
        return self._model.decode([int(i) for i in ids], skip_special_tokens)


# ggml sends lines in pieces: one log record per full line
_LEVELS = (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR)
_line = []


def _log(level: int, text: str) -> None:
    _line.append(text)
    if text.endswith("\n"):
        logger.log(_LEVELS[level], "".join(_line).rstrip("\n"))
        _line.clear()


_core.set_log_callback(_log)
# the callback holds a Python object: drop it while the interpreter is still alive
atexit.register(_core.set_log_callback, None)

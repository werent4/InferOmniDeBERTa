# inferomnideberta

Python bindings of [InferOmniDeBERTa](https://github.com/werent4/InferOmniDeBERTa): inference of the
[OmniDeBERTa](https://arxiv.org/abs/2612.11176) models on ggml. Embeddings, image descriptions, transcripts,
segmentation and masked words for text, images and audio, on CPU, CUDA or Metal.

## Install

```sh
pip install inferomnideberta
pip install "inferomnideberta[av]" # with pillow and soundfile
```

`load_image` (PNG, JPEG) and `load_wav` (mono 16-bit WAV) work without `[av]`, it is for the other formats.

Wheels, for Python 3.10 and newer:

| System | Devices |
|---|---|
| Linux x86_64 (glibc 2.28+) | `cpu`; `cuda` with the CUDA wheel |
| Windows x64 | `cpu`; `cuda` with the CUDA wheel |
| macOS 14+, Apple Silicon | `cpu`, `blas` (Accelerate), `metal` |

The x86 wheels need a CPU with AVX2, FMA, F16C and BMI2 (Intel Haswell, AMD Zen and newer).

### CUDA

```sh
pip install "inferomnideberta[cu12]" --extra-index-url https://werent4.github.io/InferOmniDeBERTa/whl/cu12
```

- `[cu12]` installs cuBLAS and the CUDA runtime from PyPI; only the NVIDIA driver is needed.
- GPUs: compute capability 7.5 and newer (RTX 20xx, T4 and later).
- The version is `<version>+cu12`: pip takes it over the CPU wheel of PyPI. Over an installed CPU version: `--upgrade`.
- Python 3.10 and 3.11: pip takes the CPU wheel of PyPI; build from source for CUDA.

### From source

For CUDA on Python 3.10 / 3.11 or older GPUs, for the other systems and for a build optimized for your CPU. Needs
CMake 3.20+, a C++17 compiler and Rust (`cargo`); on macOS the compiler is the one of the Xcode Command Line Tools
(`xcode-select --install`).

```sh
pip install --no-binary inferomnideberta inferomnideberta # CPU; on macOS also Metal
CMAKE_ARGS="-DGGML_CUDA=ON" pip install --no-binary inferomnideberta inferomnideberta # CUDA: device="cuda"
```

Or from the repo:

```sh
git clone --recursive https://github.com/werent4/InferOmniDeBERTa && cd InferOmniDeBERTa
pip install .
```

## Usage

```python
import inferomnideberta as omni
import soundfile # [av]
from PIL import Image # [av]

model = omni.Model.from_pretrained("knowledgator/OmniDeBERTa-300M-A115M-Base", ftype="q8_0")
# or a local file: omni.Model("OmniDeBERTa-300M-A115M-Base-q8_0.gguf"); device="metal" or "cuda": on the GPU

a = model.embed("two cats on a blanket") # [dim]
b = model.embed(Image.open("cats.png"))
score = float(a @ b)
docs = model.embed_batch([Image.open("cats.png"), omni.load_wav("speech.wav"), "some text"])  # [3, dim]

# search: put the task prompts of the checkpoint into the text
q = model.embed("task: search result | query: " + query)
d = model.embed("title: none | text: " + document)

# generation, segmentation and masked words (300M-A115M-Base only)
caption = model.describe(Image.open("cats.png"))
text = model.transcribe(omni.load_wav("speech.wav"))
text = model.transcribe(soundfile.read("speech.flac"))  # any (waveform, sampling_rate), mono, 16 kHz
seg = model.segment(Image.open("cats.png"), "the cat on the left")  # seg.mask: bool [grid, grid], seg.boxes
words = model.fill_mask("Paris is the [MASK] of France.")[0]       # [Prediction(token, id, score)]
```
# inferomnideberta

Python bindings of [InferOmniDeBERTa](https://github.com/werent4/InferOmniDeBERTa): inference of the
[OmniDeBERTa](https://arxiv.org/abs/2612.11176) models on ggml. Embeddings, image descriptions, transcripts,
segmentation and masked words for text, images and audio, on CPU, CUDA or Metal.

## Install

From source (Python 3.10+). Needs CMake 3.20+, a C++17 compiler and Rust (`cargo`). `".[av]"` instead of `.` adds
pillow and soundfile: images and audio of more formats than `load_image` (PNG, JPEG) and `load_wav` (mono 16-bit WAV).

```sh
git clone --recursive https://github.com/werent4/InferOmniDeBERTa && cd InferOmniDeBERTa
```

### Windows, Linux

```sh
pip install . # CPU
CMAKE_ARGS="-DGGML_CUDA=ON" pip install . # CUDA: device="cuda"
```

### macOS

```sh
pip install . # CPU and Metal: device="metal"
```

The C++17 compiler is the one of the Xcode Command Line Tools (`xcode-select --install`). ggml builds Metal and BLAS
(Accelerate) on macOS by default, no flags.

## Usage

```python
import inferomnideberta as omni
import soundfile
from PIL import Image

model = omni.Model.from_pretrained("knowledgator/OmniDeBERTa-300M-A115M-Base", ftype="q8_0", device="cuda")
# or a local file: omni.Model("OmniDeBERTa-300M-A115M-Base-q8_0.gguf", device="cuda")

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
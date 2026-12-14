# inferomnideberta

Python bindings of [InferOmniDeBERTa](https://github.com/werent4/InferOmniDeBERTa): inference of the
[OmniDeBERTa](https://arxiv.org/abs/2612.11176) models on ggml. Embeddings, image descriptions, transcripts,
segmentation and masked words for text, images and audio, on CPU, CUDA or Metal.

## Install

From source (Python 3.10+). Needs CMake 3.20+, a C++17 compiler and Rust (`cargo`):

```sh
git clone --recursive https://github.com/werent4/InferOmniDeBERTa && cd InferOmniDeBERTa
pip install ".[hub]" # CPU; [hub] adds huggingface_hub for from_pretrained
CMAKE_ARGS="-DGGML_CUDA=ON" pip install ".[hub]"    # CUDA
```

On macOS the plain install includes Metal: `device="metal"`.

## Usage

```python
import inferomnideberta as omni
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
seg = model.segment(Image.open("cats.png"), "the cat on the left")  # seg.mask: bool [grid, grid], seg.boxes
words = model.fill_mask("Paris is the [MASK] of France.")[0]       # [Prediction(token, id, score)]
```
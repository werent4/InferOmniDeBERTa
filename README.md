# InferOmniDeBERTa

C++ and Python inference of the [OmniDeBERTa](https://arxiv.org/abs/2612.11176) models on
[ggml](https://github.com/ggml-org/ggml):
embeddings, image descriptions, transcripts, segmentation and masked words for text, images and audio,
on CPU, CUDA, Metal and BLAS. One encoder for the three modalities, weights in fp32, fp16 or q8_0.

## Models

| Checkpoint | Layers | Parameters | What it does |
|---|---|---|---|
| [OmniDeBERTa-300M-A115M-Base](https://huggingface.co/knowledgator/OmniDeBERTa-300M-A115M-Base) | 16 | 300M | embeddings, descriptions, transcripts, segmentation, masked words |
| [OmniDeBERTa-300M-A115M-Embedder](https://huggingface.co/knowledgator/OmniDeBERTa-300M-A115M-Embedder) | 16 | 300M | embeddings |
| [OmniDeBERTa-170M-A60M-Embedder](https://huggingface.co/knowledgator/OmniDeBERTa-170M-A60M-Embedder) | 8 | 168M | embeddings |
| [OmniDeBERTa-100M-A30M-Embedder](https://huggingface.co/knowledgator/OmniDeBERTa-100M-A30M-Embedder) | 4 | 102M | embeddings |

Every checkpoint has its GGUF files in `gguf/`: `<model>-fp32.gguf`, `<model>-fp16.gguf` and `<model>-q8_0.gguf`.
One file is all the library needs:

```sh
hf download knowledgator/OmniDeBERTa-100M-A30M-Embedder gguf/OmniDeBERTa-100M-A30M-Embedder-q8_0.gguf --local-dir .
```

## Build

Platforms: Linux, Windows (MSVC), macOS (Apple Silicon).

Requirements: CMake 3.20+, a C++17 compiler (GCC, Clang or MSVC) and Rust (`cargo`, for the tokenizer of
[tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp)). The dependencies are git submodules:

```sh
git clone --recursive https://github.com/werent4/InferOmniDeBERTa && cd InferOmniDeBERTa
cmake -B build
cmake --build build -j
```

| Backend | Configure |
|---|---|
| CPU | `cmake -B build` |
| CUDA | `cmake -B build -DGGML_CUDA=ON` |
| BLAS | `cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS` |
| Metal (macOS) | `cmake -B build`: on macOS ggml builds Metal and BLAS (Accelerate) by default |

- The build is Release unless `CMAKE_BUILD_TYPE` says otherwise.
- On the CPU, the llamafile matrix kernels of ggml are on by default; `-DGGML_LLAMAFILE=OFF` turns them off.
- The library is static by default; `-DBUILD_SHARED_LIBS=ON` makes it one shared library with ggml, cJSON and the
  tokenizer inside (see [Usage](#usage)). `-DOMNI_BUILD_EXAMPLES=OFF` skips the examples.
- `-DOMNI_TIMINGS=ON` measures the preprocessing, the forward pass and the postprocessing of `Model::run`
  (`Results::timings`); off, the timing code is not compiled in and the timings stay zeros. The benchmark needs it.
- Windows: `cmake --build build --config Release`. A CUDA older than the Visual Studio needs
  `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`.

## Convert a checkpoint

The GGUF files on Hugging Face are made with `scripts/convert.py`; it is needed only for a checkpoint of your own or
another export. It writes one GGUF file with everything the library loads: the weights, the configs and the
tokenizer of the checkpoint, by default `<model>/gguf/<model>-<ftype>.gguf` (`--outfile` for another path).

```sh
pip install --group convert   # pip 25.1+
hf download knowledgator/OmniDeBERTa-300M-A115M-Base --local-dir OmniDeBERTa-300M-A115M-Base
python scripts/convert.py --model OmniDeBERTa-300M-A115M-Base --ftype fp32
python scripts/convert.py --model OmniDeBERTa-300M-A115M-Base --ftype fp16
python scripts/convert.py --model OmniDeBERTa-300M-A115M-Base --ftype q8_0
```

`--modalities text,image` exports only these modalities (text always): a smaller file, which loads them by default.

## Usage

```cpp
#include "omnideberta.h"

omni::Options options;
options.device = omni::Device::CUDA; // CPU, CUDA, METAL or BLAS
omni::Model model = omni::Model::load("OmniDeBERTa-300M-A115M-Base-q8_0.gguf", options);

// embeddings, L2-normalized, in one space for the three modalities
std::vector<float> a = model.embed("two cats on a blanket");
std::vector<float> b = model.embed(omni::loadImage("cats.png"));
float score = omni::similarity(a, b);

// search: the prompts of the checkpoint go into the text itself
std::vector<float> q = model.embed("task: search result | query: " + query);
std::vector<float> d = model.embed("title: none | text: " + document);

// generation, segmentation and masked words (300M-A115M-Base)
std::string caption = model.describe(omni::loadImage("cats.png"));
std::string text = model.transcribe(omni::loadWav("speech.wav"));
omni::Segmentation mask = model.segment(omni::loadImage("cats.png"), "the cat on the left");
std::vector<omni::Prediction> words = model.fillMask("Paris is the [MASK] of France.")[0];
```

- A sample is one input: a text, an image, an audio clip or several of them in order (`{"Look at this", image}`).
  The `*Batch` methods (`embedBatch`, `describeBatch`, ...) run several samples in one forward pass.
- `embed` encodes the text as it is, without the task prompts of the checkpoint. For search, put them into the text,
  as above: `task: search result | query: ` before a query, `title: none | text: ` before a document. With them the
  embeddings match the checkpoint's in sentence-transformers; without them they are raw and search is worse. The
  prompts of the other tasks are in `config_sentence_transformers.json` of the checkpoint.
- `Options::modalities` loads only the modalities you need (text always); `Options::n_threads` sets the CPU threads.
- `model.supports(task)` says what the loaded checkpoint can do; `model.run` gives the raw outputs and the timings.
- The messages of the library and of ggml go to stderr; `omni::setLogCallback` sends them elsewhere (a callback that
  does nothing silences them). Errors are exceptions that say what went wrong.
- Images: PNG or JPEG. Audio: mono 16-bit PCM WAV at 16 kHz.
- A `Model` is not thread-safe: one call at a time.

The whole API is in [include/omnideberta.h](include/omnideberta.h). In a CMake project:

```cmake
add_subdirectory(InferOmniDeBERTa)
target_link_libraries(app PRIVATE omnideberta)
```

Or without a copy of the sources, from the archive of a release (the "Source code" archives of GitHub have no
submodules and do not build); `<version>` is the release you want, its SHA-256 is in the `.sha256` next to the archive:

```cmake
include(FetchContent)
FetchContent_Declare(omnideberta
    URL https://github.com/werent4/InferOmniDeBERTa/releases/download/v<version>/inferomnideberta-<version>.tar.gz
    URL_HASH SHA256=<the hash of inferomnideberta-<version>.tar.gz.sha256>
)
FetchContent_MakeAvailable(omnideberta)
target_link_libraries(app PRIVATE omnideberta)
```

Rust is needed here too (see [Build](#build)).

In any other project, the shared library and the header are all it takes (only the API is exported, so it does not
clash with another ggml of the program):

```sh
cmake -B build-shared -DBUILD_SHARED_LIBS=ON && cmake --build build-shared -j
cmake --install build-shared --component omnideberta --prefix dist   # dist/include/omnideberta.h, dist/lib/libomnideberta.so
g++ -std=c++17 app.cpp -Idist/include -Ldist/lib -lomnideberta -Wl,-rpath,'$ORIGIN/dist/lib'
```

On Windows: `dist/bin/omnideberta.dll` and `dist/lib/omnideberta.lib`; build the program with `/DOMNI_SHARED`, `/MD`
and an MSVC no older than the library's (the API passes `std::string` and `std::vector`).

### Examples

`build/examples/<name>_example <model.gguf> [cpu|cuda|blas|metal]`:

| Example | What it shows |
|---|---|
| `embeddings_example` | texts, an image and a clip in one space |
| `mixed_batch_example` | samples of text, images and audio together in one batch |
| `describe_example` | a description of an image |
| `transcribe_example` | the transcript of a clip |
| `segment_example` | referring segmentation, the mask and the boxes drawn into a PNG |
| `mlm_example` | the words for the `[MASK]` tokens of a text |

## Python

```sh
pip install inferomnideberta # CPU; on macOS also Metal: device="metal"
pip install "inferomnideberta[cu12]" --extra-index-url https://werent4.github.io/InferOmniDeBERTa/whl/cu12 # CUDA
```

**The CUDA wheels need Python 3.12+** and an **NVIDIA driver**; `[av]` adds pillow and soundfile (images and audio of more
formats). The wheels, the GPUs and the build from source: [python/README.md](python/README.md#install). From the
cloned repo: `pip install .` (`CMAKE_ARGS="-DGGML_CUDA=ON"` for CUDA).

### Usage

```python
import inferomnideberta as omni

model = omni.Model.from_pretrained("knowledgator/OmniDeBERTa-300M-A115M-Base", ftype="q8_0")
a = model.embed("two cats on a blanket")          # float32 numpy [dim]
b = model.embed(omni.load_image("cats.png"))
score = float(a @ b)
caption = model.describe(omni.load_image("cats.png"))
```

More usage: [python/README.md](python/README.md).

### Tests

pytest against the installed package. The embeddings are compared with golden ones from HF transformers
(`tests/golden`, made with `scripts/make_golden.py`) on the fp32 GGUF of OmniDeBERTa-100M-A30M-Embedder (about 420 MB),
downloaded from Hugging Face at the pinned revision or taken from `OMNI_TEST_EMBEDDER`, and checked by its SHA-256.
`OMNI_TEST_DEVICE=cuda` (or `metal`) runs them on the GPU.

```sh
pip install .
pip install --group test     # pip 25.1+
pytest
```

## Benchmarks

The embedding of one input with OmniDeBERTa-100M-A30M-Embedder against ONNX Runtime 1.32 with the `onnx/` graphs of
the checkpoint and against HF transformers with the checkpoint itself, on a laptop (Intel Core i5-13420H, NVIDIA GeForce
RTX 4050 Laptop). Milliseconds per input for the whole call (preprocessing included) and MiB, lower is better. All the
inputs and the method, and how to run it: [benchmarks/](benchmarks/README.md).

**GPU**

| Engine | Weights | Peak RAM on the host, text 1024 | Text 128 | Text 1024 | Image | Speech 10 s |
|---|---|---|---|---|---|---|
| **InferOmniDeBERTa** | fp32 | 365 | 2.5 | 26.1 | 11.0 | 8.8 |
| **InferOmniDeBERTa** | fp16 | 437 | **2.0** | **22.2** | 9.7 | **7.8** |
| **InferOmniDeBERTa** | q8_0 | **351** | **2.0** | 22.5 | **9.6** | 7.9 |
| ONNX Runtime | fp32 | 710 | 3.2 | 41.1 | 10.2 | 10.1 |
| ONNX Runtime | fp16 | 797 | 3.2 | 30.0 | 9.6 | 8.7 |
| ONNX Runtime | int8 weight-only | 664 | 3.4 | 41.7 | 10.7 | 10.5 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 758 | 12.8 | 100.3 | 28.8 | 41.7 |
| HF transformers | fp32 | 1067 | 4.5 | 23.0 | 11.6 | 11.1 |

**CPU** (8 threads)

| Engine | Weights | Peak RAM, text 1024 | Text 128 | Text 1024 | Image | Speech 10 s |
|---|---|---|---|---|---|---|
| **InferOmniDeBERTa** | fp32 | 538 | 29.6 | 363.6 | 70.5 | 74.5 |
| **InferOmniDeBERTa** | fp16 | 420 | 33.0 | 398.1 | 79.6 | 82.7 |
| **InferOmniDeBERTa** | q8_0 | **368** | 19.6 | 295.4 | 50.7 | **56.0** |
| ONNX Runtime | fp32 | 1291 | 20.4 | 304.0 | 59.0 | 63.1 |
| ONNX Runtime | fp16 | 1304 | 37.6 | 411.1 | 79.6 | 85.0 |
| ONNX Runtime | int8 weight-only | 1121 | 30.6 | 322.9 | 70.2 | 74.7 |
| ONNX Runtime | int8 W8A8, accuracy_level 4 | 1160 | 19.7 | 296.5 | 58.2 | 62.5 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 1138 | **12.0** | **233.0** | **41.8** | 59.3 |
| HF transformers | fp32 | 786 | 37.5 | 258.4 | 65.0 | 68.2 |

## Citation

```bibtex
@misc{shtopko2026omnideberta,
  title         = {{OmniDeBERTa}: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech},
  author        = {Shtopko, Mykhailo and Stepanov, Ihor and Vodianytskyi, Dmytro and Lukashov, Oleksandr},
  year          = {2026},
  eprint        = {2612.11176},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.11176}
}
```

## License

Apache-2.0, see [LICENSE](LICENSE). The library includes third-party code under permissive licenses: ggml (MIT),
cJSON (MIT), stb (MIT or public domain), tokenizers-cpp and Hugging Face `tokenizers` (Apache-2.0) with their Rust
dependencies (MIT / Apache-2.0, Oniguruma under BSD-2-Clause); the Python module also includes nanobind
(BSD-3-Clause). The OmniDeBERTa models are released under Apache-2.0 on Hugging Face.

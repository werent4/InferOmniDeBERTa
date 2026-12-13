# Benchmarks

The embedding of one input with OmniDeBERTa-100M-A30M-Embedder (an embedding-only model), against ONNX Runtime 1.32
with the `onnx/` graphs of the checkpoint, on a laptop: CPU Intel Core i5-13420H (8 threads on its 4 performance
cores, pinned with `taskset -c 0-7`, for both engines), GPU NVIDIA GeForce RTX 4050 Laptop (6 GB, CUDA). Inputs:
texts of exactly 64 to 1024 tokens, one image (every image is resized to 256×256: 256 patches) and speech clips of 6
to 30 s, one input per call. Every run loads only what its input needs: OmniDeBERTa.cpp the text path and that
modality, ONNX Runtime the graph of that modality. To reproduce: [Run](#run).

- **Whole call**: the median of 20 calls after a warm-up, preprocessing included (OmniDeBERTa.cpp in C++; ONNX
  Runtime with the processor of the checkpoint in Python, on one torch thread as OmniDeBERTa.cpp's). **Forward
  pass**: the graph alone (`Results::timings.forward_ms`; `session.run`). The median of 3 rounds of that.
- **RAM the model keeps**: the Pss after the calls minus the Pss before loading. **Peak RAM**: the peak RSS while
  loading and running minus the RSS before loading. Both include the tokenizer and the preprocessing.
- OmniDeBERTa.cpp on the CPU with the llamafile matrix kernels of ggml (`GGML_LLAMAFILE`, on by default).
- ONNX Runtime with the graphs that match the weights of OmniDeBERTa.cpp: fp32, fp16 and, for q8_0, `_quantized`:
  int8 W8A8 SmoothQuant, the activations quantized to int8 at every call (`DynamicQuantizeLinear` +
  `MatMulInteger`). OmniDeBERTa.cpp q8_0 is W8A8 too on the CPU: ggml quantizes the activations to q8_0 and
  multiplies int8 by int8, by blocks of 32. On the CPU, ONNX Runtime keeps its default memory arena.
- On the GPU, OmniDeBERTa.cpp fp32 runs its matrix products in TF32, as ggml does. The int8 W8A8 SmoothQuant graph
  runs part of its operators on the CPU under the CUDA provider.

## CPU: speed

**Whole call**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 17.1 | 29.8 | 60.4 | 148.1 | 419.5 | 72.7 | 45.4 | 78.3 | 335.4 |
| **OmniDeBERTa.cpp** | fp16 | 18.4 | 33.4 | 68.5 | 164.2 | 483.9 | 88.3 | 50.3 | 85.9 | 367.1 |
| **OmniDeBERTa.cpp** | q8_0 | 17.4 | 31.8 | 66.8 | 180.7 | 484.8 | 89.0 | 49.3 | 85.8 | 366.4 |
| ONNX Runtime | fp32 | 11.2 | 20.6 | 44.6 | 111.0 | 311.5 | 59.4 | 36.3 | 63.9 | 254.7 |
| ONNX Runtime | fp16 | 26.8 | 37.8 | 66.0 | 152.9 | 419.5 | 80.3 | 55.1 | 86.0 | 321.4 |
| ONNX Runtime | int8 W8A8 SmoothQuant | **6.5** | **11.9** | **28.1** | **76.2** | **239.4** | **42.5** | **32.6** | **60.5** | **243.8** |

**Forward pass of the graph only**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 17.0 | 29.6 | 60.1 | 147.6 | 418.6 | 69.2 | 43.7 | 75.4 | 325.8 |
| **OmniDeBERTa.cpp** | fp16 | 18.3 | 33.2 | 68.1 | 163.7 | 482.9 | 84.4 | 48.6 | 83.1 | 357.5 |
| **OmniDeBERTa.cpp** | q8_0 | 17.3 | 31.6 | 66.5 | 180.1 | 483.8 | 84.7 | 47.5 | 82.9 | 356.6 |
| ONNX Runtime | fp32 | 10.7 | 20.0 | 43.8 | 109.8 | 309.6 | 53.5 | 33.5 | 59.9 | 244.4 |
| ONNX Runtime | fp16 | 26.3 | 37.1 | 65.1 | 151.6 | 417.5 | 74.3 | 52.3 | 81.9 | 311.1 |
| ONNX Runtime | int8 W8A8 SmoothQuant | **6.0** | **11.3** | **27.2** | **74.9** | **237.4** | **36.6** | **29.8** | **56.4** | **233.5** |

## CPU: memory


**RAM the loaded model keeps**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 364 | 366 | 374 | 407 | 525 | 469 | 465 | 487 | 597 |
| **OmniDeBERTa.cpp** | fp16 | 246 | 248 | 256 | 289 | 407 | 314 | 309 | 331 | 442 |
| **OmniDeBERTa.cpp** | q8_0 | **191** | **194** | **202** | **235** | **355** | **242** | **237** | **259** | **374** |
| ONNX Runtime | fp32 | 550 | 551 | 583 | 710 | 1289 | 706 | 669 | 713 | 1072 |
| ONNX Runtime | fp16 | 442 | 477 | 527 | 703 | 1283 | 655 | 608 | 650 | 1084 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 405 | 327 | 450 | 620 | 1127 | 430 | 381 | 409 | 905 |

**Peak RAM, loading and running**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 365 | 367 | 375 | 407 | 526 | 470 | 465 | 487 | 598 |
| **OmniDeBERTa.cpp** | fp16 | 247 | 249 | 257 | 289 | 408 | 315 | 310 | 332 | 442 |
| **OmniDeBERTa.cpp** | q8_0 | **192** | **194** | **202** | **235** | **355** | **242** | **237** | **259** | **374** |
| ONNX Runtime | fp32 | 550 | 551 | 583 | 710 | 1290 | 706 | 669 | 713 | 1072 |
| ONNX Runtime | fp16 | 442 | 477 | 527 | 703 | 1283 | 655 | 608 | 650 | 1085 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 405 | 327 | 450 | 620 | 1127 | 430 | 381 | 409 | 905 |


## GPU: speed


**Whole call**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 2.1 | 2.7 | 4.3 | 9.0 | 26.7 | 10.5 | 5.8 | 9.0 | 32.4 |
| **OmniDeBERTa.cpp** | fp16 | **1.6** | **2.1** | **3.4** | **6.9** | **22.8** | 9.5 | **5.0** | **7.7** | **29.2** |
| **OmniDeBERTa.cpp** | q8_0 | **1.6** | 2.2 | 3.5 | 7.0 | 22.9 | **9.3** | **5.0** | **7.7** | **29.2** |
| ONNX Runtime | fp32 | 2.4 | 3.2 | 5.5 | 13.5 | 41.1 | 10.5 | 6.7 | 10.2 | 37.9 |
| ONNX Runtime | fp16 | 2.4 | 3.3 | 5.3 | 10.7 | 30.1 | 9.8 | 6.2 | 9.0 | **29.2** |
| ONNX Runtime | int8 W8A8 SmoothQuant | 8.2 | 12.8 | 22.5 | 44.6 | 100.8 | 29.2 | 27.0 | 42.0 | 128.1 |

**Forward pass of the graph only**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 2.0 | 2.6 | 4.0 | 8.4 | 25.7 | 7.0 | 4.1 | 6.2 | 23.9 |
| **OmniDeBERTa.cpp** | fp16 | **1.5** | **2.0** | **3.1** | **6.4** | **21.9** | 5.8 | **3.3** | **4.8** | 20.7 |
| **OmniDeBERTa.cpp** | q8_0 | **1.5** | **2.0** | 3.2 | 6.5 | 22.0 | 5.7 | **3.3** | 4.9 | 20.6 |
| ONNX Runtime | fp32 | 2.1 | 2.8 | 4.9 | 12.6 | 39.6 | 5.9 | 4.5 | 6.9 | 28.6 |
| ONNX Runtime | fp16 | 2.1 | 2.9 | 4.6 | 9.8 | 28.6 | **5.3** | 3.9 | 5.6 | **19.9** |
| ONNX Runtime | int8 W8A8 SmoothQuant | 7.7 | 12.2 | 21.6 | 43.4 | 98.9 | 23.3 | 24.2 | 38.0 | 118.0 |

## GPU: memory

**GPU memory of the process** (the CUDA context included)

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 348 | 350 | 358 | 388 | 506 | 452 | 448 | 470 | 576 |
| **OmniDeBERTa.cpp** | fp16 | 232 | 234 | 242 | 274 | 396 | 300 | 292 | 314 | 424 |
| **OmniDeBERTa.cpp** | q8_0 | 180 | **182** | **192** | **222** | **342** | **232** | **224** | 248 | **354** |
| ONNX Runtime | fp32 | 618 | 618 | 618 | 618 | 1130 | 618 | 618 | 618 | 1130 |
| ONNX Runtime | fp16 | 368 | 368 | 368 | 368 | 1136 | 368 | 368 | 368 | 624 |
| ONNX Runtime | int8 W8A8 SmoothQuant | **170** | 234 | 234 | 362 | 1130 | 234 | 234 | **234** | 618 |

**Peak RAM on the host, loading and running**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **OmniDeBERTa.cpp** | fp32 | 346 | 346 | **331** | **331** | **332** | **332** | **332** | **333** | **340** |
| **OmniDeBERTa.cpp** | fp16 | 401 | 401 | 401 | 403 | 404 | 403 | 404 | 405 | 410 |
| **OmniDeBERTa.cpp** | q8_0 | **334** | **334** | 334 | 334 | 337 | 336 | 336 | 338 | 342 |
| ONNX Runtime | fp32 | 730 | 718 | 706 | 696 | 732 | 728 | 891 | 905 | 947 |
| ONNX Runtime | fp16 | 790 | 792 | 772 | 771 | 799 | 790 | 964 | 988 | 1009 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 709 | 713 | 651 | 662 | 716 | 676 | 731 | 731 | 955 |


## Run

`examples/bench_example.cpp` (OmniDeBERTa.cpp, built with `-DOMNI_TIMINGS=ON`) and `bench_onnx.py` (ONNX Runtime
and HF transformers) embed one input and print one JSON line each; `bench_onnx.py table` makes the tables above
from these lines. The model: the checkpoint with its `onnx/` graphs, converted to fp32, fp16 and q8_0
(see [Convert a checkpoint](../README.md#convert-a-checkpoint)).

```sh
pip install -r benchmarks/requirements.txt
cmake -B build -DOMNI_TIMINGS=ON && cmake --build build -j
M=OmniDeBERTa-100M-A30M-Embedder

# the inputs: texts of 64 to 1024 tokens, one image, speech clips of 6 to 30 s
python benchmarks/bench_onnx.py inputs --model $M --out bench/inputs

# CPU: every input, every weight type of OmniDeBERTa.cpp and every ONNX graph
for i in bench/inputs/*.txt bench/inputs/*.png bench/inputs/*.wav; do
  for f in fp32 fp16 q8_0; do build/examples/bench_example $M $i cpu --threads 8 --ftype $f; done
  for v in fp32 fp16 quantized; do python benchmarks/bench_onnx.py onnx --model $M --input $i --threads 8 --variant $v; done
done 2>/dev/null | tee bench/cpu.jsonl
python benchmarks/bench_onnx.py table --device cpu bench/cpu.jsonl

# GPU: gpu-memory adds the peak GPU memory of the process
for i in bench/inputs/*.txt bench/inputs/*.png bench/inputs/*.wav; do
  for f in fp32 fp16 q8_0; do python benchmarks/bench_onnx.py gpu-memory -- build/examples/bench_example $M $i cuda --ftype $f; done
  for v in fp32 fp16 quantized; do python benchmarks/bench_onnx.py gpu-memory -- python benchmarks/bench_onnx.py onnx --model $M --input $i --device cuda --variant $v; done
done 2>/dev/null | tee bench/cuda.jsonl
python benchmarks/bench_onnx.py table --device cuda bench/cuda.jsonl
```
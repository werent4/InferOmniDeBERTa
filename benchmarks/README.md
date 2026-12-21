# Benchmarks

The embedding of one input with OmniDeBERTa-100M-A30M-Embedder (an embedding-only model), against ONNX Runtime 1.32
with the `onnx/` graphs of the checkpoint and against HF transformers 5.23 (PyTorch 2.15) with the checkpoint itself,
on a laptop: CPU Intel Core i5-13420H (8 threads on its 4 performance cores, pinned with `taskset -c 0-7`, for every
engine), GPU NVIDIA GeForce RTX 4050 Laptop (6 GB, CUDA). Inputs: texts of exactly 64 to 1024 tokens, one image (every
image is resized to 256×256: 256 patches) and speech clips of 6 to 30 s, one input per call. Every run loads only what
its input needs: InferOmniDeBERTa the text path and that modality, ONNX Runtime the graph of that modality. To
reproduce: [Run](#run).

- **Whole call**: the median of 20 calls after a warm-up, preprocessing included. The median of 10 rounds of that on the CPU, of 5 on the GPU, the engines interleaved, 3 s apart.
- **Peak RAM**: the peak RSS while loading and running minus the RSS before loading, the tokenizer and the
  preprocessing included.
- InferOmniDeBERTa on the CPU with the llamafile matrix kernels of ggml (`GGML_LLAMAFILE`, on by default). q8_0 is
  W8A8 on the CPU: the weights are repacked at load into 8×8 blocks, ggml quantizes the activations to q8_0 and multiplies int8 by int8, by blocks of 32.
- ONNX Runtime with every graph of the checkpoint: fp32, fp16, `_int8` (int8 weight-only: `MatMulNBits`, 8-bit
  weights by blocks of 32, activations in fp32), `_int8` with `accuracy_level` 4 (ONNX Runtime quantizes the
  activations to int8 by blocks of 32 too, the arithmetic of q8_0; CPU only, the graph is written by `bench_onnx.py`)
  and `_quantized` (int8 W8A8 SmoothQuant, the activations quantized to int8 at every call: `DynamicQuantizeLinear` +
  `MatMulInteger`). On the CPU, ONNX Runtime keeps its default memory arena.
- HF transformers: `AutoModel` in fp32, under `torch.inference_mode`.

## GPU: memory

**Peak RAM on the host, loading and running**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **InferOmniDeBERTa** | fp32 | 378 | 378 | 362 | 363 | 365 | 370 | 371 | 372 | 377 |
| **InferOmniDeBERTa** | fp16 | 434 | 434 | 434 | 435 | 437 | 443 | 444 | 445 | 450 |
| **InferOmniDeBERTa** | q8_0 | **348** | **348** | **349** | **349** | **351** | **357** | **358** | **359** | **364** |
| ONNX Runtime | fp32 | 733 | 733 | 693 | 733 | 710 | 743 | 899 | 903 | 960 |
| ONNX Runtime | fp16  | 785 | 789 | 770 | 773 | 797 | 808 | 971 | 994 | 1021 |
| ONNX Runtime | int8 weight-only | 689 | 664 | 653 | 658 | 664 | 677 | 856 | 850 | 885 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 708 | 710 | 719 | 676 | 758 | 662 | 734 | 717 | 906 |
| HF transformers | fp32 | 1077 | 1079 | 1079 | 1062 | 1067 | 1157 | 1272 | 1297 | 1289 |

## GPU: speed

**Whole call**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **InferOmniDeBERTa** | fp32 | 1.9 | 2.5 | 4.2 | 9.1 | 26.1 | 11.0 | 5.6 | 8.8 | 31.0 |
| **InferOmniDeBERTa** | fp16 | 1.5 | **2.0** | **3.3** | **7.1** | **22.2** | 9.7 | **4.8** | **7.8** | 27.9 |
| **InferOmniDeBERTa** | q8_0 | **1.4** | **2.0** | **3.3** | 7.3 | 22.5 | **9.6** | 4.9 | 7.9 | 27.9 |
| ONNX Runtime | fp32 | 2.4 | 3.2 | 5.4 | 13.3 | 41.1 | 10.2 | 6.5 | 10.1 | 37.7 |
| ONNX Runtime | fp16  | 2.4 | 3.2 | 5.1 | 10.7 | 30.0 | 9.6 | 5.9 | 8.7 | 29.1 |
| ONNX Runtime | int8 weight-only | 2.5 | 3.4 | 5.9 | 13.8 | 41.7 | 10.7 | 6.8 | 10.5 | 38.2 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 8.1 | 12.8 | 22.5 | 40.9 | 100.3 | 28.8 | 26.8 | 41.7 | 127.2 |
| HF transformers | fp32 | 3.7 | 4.5 | 6.0 | 10.6 | 23.0 | 11.6 | 7.6 | 11.1 | **26.6** |

## CPU: memory

**Peak RAM, loading and running**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **InferOmniDeBERTa** | fp32 | 371 | 373 | 381 | 415 | 538 | 475 | 470 | 493 | 603 |
| **InferOmniDeBERTa** | fp16 | 252 | 255 | 263 | 297 | 420 | 319 | 314 | 337 | 447 |
| **InferOmniDeBERTa** | q8_0 | **197** | **200** | **208** | **243** | **368** | **248** | **242** | **265** | **379** |
| ONNX Runtime | fp32 | 553 | 532 | 587 | 711 | 1291 | 706 | 680 | 712 | 1084 |
| ONNX Runtime | fp16 | 446 | 472 | 517 | 697 | 1304 | 658 | 611 | 654 | 1094 |
| ONNX Runtime | int8 weight-only | 309 | 332 | 428 | 519 | 1121 | 425 | 398 | 419 | 865 |
| ONNX Runtime | int8 W8A8, accuracy_level 4 | 314 | 334 | 370 | 515 | 1160 | 463 | 380 | 422 | 803 |
| ONNX Runtime | int8 W8A8 SmoothQuant | 329 | 345 | 465 | 556 | 1138 | 433 | 379 | 456 | 831 |
| HF transformers | fp32 | 746 | 746 | 746 | 746 | 786 | 746 | 745 | 746 | 836 |

## CPU: speed

**Whole call**

| Engine | Weights | Text 64 | 128 | 256 | 512 | 1024 | Image | Speech 6 s | 10 s | 30 s |
|---|---|---|---|---|---|---|---|---|---|---|
| **InferOmniDeBERTa** | fp32 | 17.0 | 29.6 | 58.4 | 136.9 | 363.6 | 70.5 | 44.8 | 74.5 | 292.6 |
| **InferOmniDeBERTa** | fp16 | 18.6 | 33.0 | 66.1 | 153.6 | 398.1 | 79.6 | 49.5 | 82.7 | 318.8 |
| **InferOmniDeBERTa** | q8_0 | 11.9 | 19.6 | 39.9 | 101.0 | 295.4 | 50.7 | 33.0 | **56.0** | 239.1 |
| ONNX Runtime | fp32 | 11.1 | 20.4 | 44.3 | 110.3 | 304.0 | 59.0 | 35.9 | 63.1 | 249.9 |
| ONNX Runtime | fp16 | 26.7 | 37.6 | 65.4 | 151.1 | 411.1 | 79.6 | 54.3 | 85.0 | 315.7 |
| ONNX Runtime | int8 weight-only | 20.0 | 30.6 | 55.7 | 120.0 | 322.9 | 70.2 | 45.8 | 74.7 | 263.4 |
| ONNX Runtime | int8 W8A8, accuracy_level 4 | 10.0 | 19.7 | 43.9 | 106.0 | 296.5 | 58.2 | 34.4 | 62.5 | 245.4 |
| ONNX Runtime | int8 W8A8 SmoothQuant | **6.5** | **12.0** | **27.9** | **74.2** | **233.0** | **41.8** | **32.1** | 59.3 | 238.4 |
| HF transformers | fp32 | 26.7 | 37.5 | 56.8 | 105.3 | 258.4 | 65.0 | 47.0 | 68.2 | **223.8** |

## Run

`examples/bench_example.cpp` (InferOmniDeBERTa, built with `-DOMNI_TIMINGS=ON`) and `bench_onnx.py` (ONNX Runtime
and HF transformers) embed one input and print one JSON line each; `bench_onnx.py table` makes the tables above from
these lines. The model: the checkpoint with its `onnx/` graphs, converted to fp32, fp16 and q8_0
(see [Convert a checkpoint](../README.md#convert-a-checkpoint)).

```sh
pip install --group bench
cmake -B build -DOMNI_TIMINGS=ON && cmake --build build -j
cmake -B build-cuda -DGGML_CUDA=ON -DOMNI_TIMINGS=ON && cmake --build build-cuda -j
M=OmniDeBERTa-100M-A30M-Embedder

# the inputs: texts of 64 to 1024 tokens, one image, speech clips of 6 to 30 s
python benchmarks/bench_onnx.py inputs --model $M --out bench/inputs

# CPU: 10 rounds of every input with every weight type of InferOmniDeBERTa, every ONNX graph and HF transformers
for r in {1..10}; do
  for i in bench/inputs/*.{txt,png,wav}; do
    for f in fp32 fp16 q8_0; do
      taskset -c 0-7 build/examples/bench_example $M/gguf/$M-$f.gguf $i cpu --threads 8; sleep 3
    done
    for v in fp32 fp16 int8 int8-acc4 quantized; do
      taskset -c 0-7 python benchmarks/bench_onnx.py onnx --model $M --input $i --threads 8 --variant $v; sleep 3
    done
    taskset -c 0-7 python benchmarks/bench_onnx.py hf --model $M --input $i --threads 8; sleep 3
  done
done 2>/dev/null | tee bench/cpu.jsonl
python benchmarks/bench_onnx.py table --device cpu bench/cpu.jsonl

# GPU: 5 rounds; no int8-acc4 (accuracy_level is of the CPU)
for r in {1..5}; do
  for i in bench/inputs/*.{txt,png,wav}; do
    for f in fp32 fp16 q8_0; do
      build-cuda/examples/bench_example $M/gguf/$M-$f.gguf $i cuda; sleep 3
    done
    for v in fp32 fp16 int8 quantized; do
      python benchmarks/bench_onnx.py onnx --model $M --input $i --device cuda --variant $v; sleep 3
    done
    python benchmarks/bench_onnx.py hf --model $M --input $i --device cuda; sleep 3
  done
done 2>/dev/null | tee bench/cuda.jsonl
python benchmarks/bench_onnx.py table --device cuda bench/cuda.jsonl
```

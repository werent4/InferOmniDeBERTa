# Benchmarks

Embeddings with OmniDeBERTa-100M-A30M-Embedder (an embedding-only model), against ONNX Runtime 1.32 with the `onnx/`
graphs of the checkpoint and against HF transformers 5.23 (PyTorch 2.15) with the checkpoint itself, on a laptop: CPU
Intel Core i5-13420H (8 threads on its 4 performance cores, pinned with `taskset -c 0-7`, for every engine), GPU
NVIDIA GeForce RTX 4050 Laptop (6 GB, CUDA). Inputs: texts of exactly 128, 512 and 1024 tokens, one image (every image
is resized to 256×256: 256 patches) and a speech clip of 10 s, in batches of 1, 4, 16 and 32 copies of the input per call
(`Text 512 × 4`: a text of 512 tokens, batch 4). Every run loads only what its input needs: InferOmniDeBERTa the text
path and that modality, ONNX Runtime the graph of that modality. To reproduce: [Run](#run).

- **Whole call**: the time of the call divided by the batch size, preprocessing included. The median of 5 calls after a
  warm-up, and the median of 5 rounds of that, every run in its own process, the engines interleaved, 2 s apart.
- **Peak RAM**: the peak RSS while loading and running minus the RSS before loading, the tokenizer and the
  preprocessing included.
- **GPU memory**: the peak of the process in `nvidia-smi`, the CUDA context included.
- **—**: out of memory. ONNX Runtime on text 1024 × 32 was tried once for every graph, apart from the rounds: out of the
  GPU memory, and on the CPU out of a limit of 16 GB (the laptop has 16).
- InferOmniDeBERTa on the CPU with the llamafile matrix kernels of ggml (`GGML_LLAMAFILE`, on by default). q8_0 is
  W8A8 on the CPU: the weights are repacked at load into 8×8 blocks, ggml quantizes the activations to q8_0 and multiplies int8 by int8, by blocks of 32.
- ONNX Runtime with every graph of the checkpoint: fp32, fp16, `_int8` (int8 weight-only: `MatMulNBits`, 8-bit
  weights by blocks of 32, activations in fp32), `_int8` with `accuracy_level` 4 (ONNX Runtime quantizes the
  activations to int8 by blocks of 32 too, the arithmetic of q8_0; CPU only, the graph is written by `bench_onnx.py`)
  and `_quantized` (int8 W8A8 SmoothQuant, the activations quantized to int8 at every call: `DynamicQuantizeLinear` +
  `MatMulInteger`). The memory arenas of ONNX Runtime grow by what is requested
  (`arena_extend_strategy` = `kSameAsRequested`), not by powers of two (its default), which reserves more memory than
  the graph needs.
- HF transformers: `AutoModel` in fp32, under `torch.inference_mode`.

## CPU: memory

**Peak RAM, loading and running, MiB**

| Input × batch | InferOmniDeBERTa<br>fp32 | ONNX Runtime<br>fp32 | HF transformers<br>fp32 | InferOmniDeBERTa<br>fp16 | ONNX Runtime<br>fp16 | InferOmniDeBERTa<br>q8_0 | ONNX Runtime<br>int8 weight-only | ONNX Runtime<br>int8 W8A8, accuracy_level 4 | ONNX Runtime<br>int8 W8A8 SmoothQuant |
|---|---|---|---|---|---|---|---|---|---|
| Text 128 × 1 | 390 | 553 | 746 | 272 | 457 | 216 | 317 | 317 | 330 |
| Text 128 × 4 | 393 | 596 | 746 | 275 | 578 | 223 | 443 | 421 | 409 |
| Text 128 × 16 | 455 | 817 | 856 | 337 | 1053 | 288 | 762 | 769 | 826 |
| Text 128 × 32 | 535 | 1172 | 1046 | 417 | 1730 | 374 | 1258 | 1278 | 1297 |
| Text 512 × 1 | 412 | 712 | 746 | 294 | 698 | 242 | 516 | 508 | 537 |
| Text 512 × 4 | 525 | 1230 | 855 | 407 | 1324 | 358 | 1110 | 1112 | 1134 |
| Text 512 × 16 | 974 | 3273 | 1486 | 856 | 4302 | 826 | 3566 | 3605 | 3636 |
| Text 512 × 32 | 1572 | 6063 | 2012 | 1454 | 7398 | 1450 | 6820 | 6893 | 6935 |
| Text 1024 × 1 | 479 | 1288 | 775 | 361 | 1293 | 308 | 1128 | 1131 | 1175 |
| Text 1024 × 4 | 790 | 3068 | 1141 | 672 | 3342 | 629 | 2997 | 3017 | 3031 |
| Text 1024 × 16 | 2034 | 10748 | 2428 | 1916 | 11022 | 1912 | 10708 | 10778 | 10835 |
| Text 1024 × 32 | 3695 | — | 4209 | 3576 | — | 3623 | — | — | — |
| Image × 1 | 471 | 692 | 746 | 316 | 620 | 244 | 394 | 463 | 438 |
| Image × 4 | 545 | 949 | 746 | 389 | 983 | 320 | 689 | 713 | 705 |
| Image × 16 | 821 | 1917 | 1011 | 666 | 2420 | 607 | 1903 | 1943 | 1952 |
| Image × 32 | 1219 | 3157 | 1446 | 1064 | 4275 | 1017 | 3491 | 3552 | 3584 |
| Speech 10 s × 1 | 504 | 711 | 745 | 349 | 630 | 276 | 404 | 418 | 418 |
| Speech 10 s × 4 | 673 | 995 | 857 | 518 | 958 | 449 | 665 | 695 | 744 |
| Speech 10 s × 16 | 1340 | 2176 | 1450 | 1185 | 2277 | 1118 | 1736 | 1774 | 2034 |
| Speech 10 s × 32 | 2236 | 3690 | 2279 | 2080 | 3970 | 2033 | 3167 | 3173 | 3688 |

## CPU: speed

**Whole call, milliseconds per input**

| Input × batch | InferOmniDeBERTa<br>fp32 | ONNX Runtime<br>fp32 | HF transformers<br>fp32 | InferOmniDeBERTa<br>fp16 | ONNX Runtime<br>fp16 | InferOmniDeBERTa<br>q8_0 | ONNX Runtime<br>int8 weight-only | ONNX Runtime<br>int8 W8A8, accuracy_level 4 | ONNX Runtime<br>int8 W8A8 SmoothQuant |
|---|---|---|---|---|---|---|---|---|---|
| Text 128 × 1 | 23.5 | 20.2 | 37.4 | 26.5 | 37.6 | 15.2 | 30.5 | 19.8 | 12.0 |
| Text 128 × 4 | 22.3 | 20.4 | 25.4 | 25.7 | 27.2 | 14.3 | 22.9 | 19.7 | 11.1 |
| Text 128 × 16 | 22.7 | 20.5 | 24.2 | 26.2 | 25.4 | 15.0 | 22.3 | 19.5 | 12.1 |
| Text 128 × 32 | 23.4 | 20.8 | 25.1 | 28.3 | 25.2 | 15.7 | 21.9 | 20.0 | 12.2 |
| Text 512 × 1 | 115.2 | 109.4 | 104.9 | 129.1 | 149.7 | 84.0 | 119.3 | 105.3 | 73.9 |
| Text 512 × 4 | 115.2 | 106.5 | 104.7 | 129.7 | 140.2 | 85.3 | 113.8 | 103.8 | 72.7 |
| Text 512 × 16 | 131.9 | 111.6 | 115.2 | 146.4 | 142.7 | 98.3 | 118.2 | 108.3 | 73.9 |
| Text 512 × 32 | 132.2 | 115.5 | 119.8 | 146.8 | 144.1 | 98.9 | 121.2 | 110.3 | 75.2 |
| Text 1024 × 1 | 296.1 | 308.4 | 255.2 | 323.1 | 411.2 | 231.8 | 325.4 | 298.0 | 232.5 |
| Text 1024 × 4 | 319.9 | 284.6 | 250.6 | 349.1 | 381.2 | 252.9 | 303.0 | 284.8 | 216.3 |
| Text 1024 × 16 | 320.8 | 300.1 | 265.6 | 350.5 | 387.5 | 254.9 | 308.4 | 296.0 | 217.2 |
| Text 1024 × 32 | 321.0 | — | 258.0 | 349.9 | — | 254.0 | — | — | — |
| Image × 1 | 56.7 | 59.0 | 64.9 | 63.4 | 79.6 | 40.2 | 70.1 | 58.2 | 41.8 |
| Image × 4 | 55.9 | 59.4 | 56.0 | 63.2 | 71.8 | 40.0 | 64.3 | 57.0 | 41.0 |
| Image × 16 | 57.8 | 60.7 | 57.7 | 65.2 | 71.1 | 42.5 | 63.1 | 59.5 | 43.3 |
| Image × 32 | 64.7 | 62.6 | 60.7 | 72.3 | 73.8 | 47.3 | 66.8 | 60.7 | 44.1 |
| Speech 10 s × 1 | 65.8 | 63.0 | 67.9 | 72.6 | 84.8 | 49.8 | 74.3 | 62.3 | 59.0 |
| Speech 10 s × 4 | 66.8 | 64.1 | 65.2 | 73.8 | 78.8 | 51.1 | 69.9 | 62.6 | 58.5 |
| Speech 10 s × 16 | 68.8 | 67.9 | 67.5 | 81.5 | 79.8 | 53.7 | 73.2 | 67.1 | 61.7 |
| Speech 10 s × 32 | 75.5 | 69.3 | 69.5 | 83.1 | 81.6 | 58.5 | 73.1 | 68.7 | 63.1 |

## GPU: memory

**GPU memory, MiB**

| Input × batch | InferOmniDeBERTa<br>fp32 | ONNX Runtime<br>fp32 | HF transformers<br>fp32 | InferOmniDeBERTa<br>fp16 | ONNX Runtime<br>fp16 [^nan] | InferOmniDeBERTa<br>q8_0 | ONNX Runtime<br>int8 weight-only | ONNX Runtime<br>int8 W8A8 SmoothQuant |
|---|---|---|---|---|---|---|---|---|
| Text 128 × 1 | 366 | 398 | 558 | 254 | 278 | 202 | 212 | 190 |
| Text 128 × 4 | 370 | 490 | 598 | 256 | 338 | 204 | 336 | 288 |
| Text 128 × 16 | 422 | 744 | 738 | 320 | 516 | 260 | 690 | 658 |
| Text 128 × 32 | 490 | 1090 | 930 | 404 | 744 | 334 | 1172 | 1160 |
| Text 512 × 1 | 402 | 620 | 580 | 290 | 448 | 238 | 444 | 402 |
| Text 512 × 4 | 530 | 1138 | 752 | 428 | 794 | 368 | 1018 | 986 |
| Text 512 × 16 | 1058 | 2926 | 1300 | 1002 | 2190 | 916 | 3406 | 3430 |
| Text 512 × 32 | 1762 | 5430 | 2042 | 1766 | 4564 | 1648 | 3492 | 3502 |
| Text 1024 × 1 | 524 | 1178 | 672 | 416 | 874 | 362 | 1048 | 1008 |
| Text 1024 × 4 | 994 | 2910 | 1032 | 908 | 2104 | 838 | 2940 | 2924 |
| Text 1024 × 16 | 2914 | 4636 | 2396 | 2918 | 3656 | 2800 | 5220 | 5230 |
| Text 1024 × 32 | 5474 | — | 4216 | 5598 | — | 5414 | — | — |
| Image × 1 | 460 | 580 | 582 | 312 | 404 | 242 | 304 | 276 |
| Image × 4 | 556 | 798 | 646 | 410 | 568 | 336 | 638 | 560 |
| Image × 16 | 946 | 1652 | 954 | 824 | 1256 | 736 | 1708 | 1648 |
| Image × 32 | 1464 | 2806 | 1344 | 1372 | 2180 | 1268 | 3168 | 3138 |
| Speech 10 s × 1 | 480 | 596 | 612 | 330 | 400 | 262 | 356 | 258 |
| Speech 10 s × 4 | 642 | 832 | 752 | 494 | 622 | 424 | 620 | 538 |
| Speech 10 s × 16 | 1278 | 1854 | 1582 | 1152 | 1534 | 1068 | 1758 | 1672 |
| Speech 10 s × 32 | 2126 | 3222 | 2626 | 2030 | 2742 | 1930 | 3282 | 3188 |

## GPU: speed

**Whole call, milliseconds per input**

| Input × batch | InferOmniDeBERTa<br>fp32 | ONNX Runtime<br>fp32 | HF transformers<br>fp32 | InferOmniDeBERTa<br>fp16 | ONNX Runtime<br>fp16 [^nan] | InferOmniDeBERTa<br>q8_0 | ONNX Runtime<br>int8 weight-only | ONNX Runtime<br>int8 W8A8 SmoothQuant |
|---|---|---|---|---|---|---|---|---|
| Text 128 × 1 | 2.3 | 3.2 | 4.5 | 1.7 | 3.3 | 1.9 | 3.5 | 12.8 |
| Text 128 × 4 | 1.5 | 2.1 | 2.5 | 1.1 | 1.6 | 1.1 | 2.1 | 9.3 |
| Text 128 × 16 | 1.5 | 1.7 | 2.1 | 1.1 | 1.0 | 1.0 | 1.7 | 9.1 |
| Text 128 × 32 | 1.6 | 1.7 | 2.1 | 1.2 | 1.0 | 1.2 | 1.7 | 9.3 |
| Text 512 × 1 | 8.4 | 14.7 | 10.7 | 6.6 | 11.4 | 6.8 | 15.0 | 46.0 |
| Text 512 × 4 | 8.2 | 11.5 | 9.2 | 7.0 | 7.4 | 6.6 | 11.8 | 41.0 |
| Text 512 × 16 | 8.4 | 11.2 | 8.9 | 7.4 | 6.5 | 7.0 | 11.0 | 42.8 |
| Text 512 × 32 | 8.5 | 11.3 | 9.0 | 7.6 | 6.6 | 7.2 | 11.0 | 43.2 |
| Text 1024 × 1 | 25.8 | 47.5 | 24.0 | 21.9 | 31.6 | 22.0 | 43.5 | 101.0 |
| Text 1024 × 4 | 23.3 | 33.7 | 21.4 | 20.7 | 20.9 | 20.3 | 33.3 | 95.2 |
| Text 1024 × 16 | 24.2 | 33.5 | 21.4 | 22.4 | 20.4 | 21.8 | 33.0 | 97.6 |
| Text 1024 × 32 | 24.1 | — | 21.6 | 22.4 | — | 21.9 | — | — |
| Image × 1 | 10.4 | 10.5 | 11.8 | 9.4 | 10.1 | 9.1 | 10.7 | 29.0 |
| Image × 4 | 9.9 | 9.2 | 9.1 | 8.8 | 7.8 | 8.8 | 9.4 | 25.1 |
| Image × 16 | 9.5 | 8.5 | 8.4 | 8.9 | 6.9 | 8.6 | 8.4 | 25.6 |
| Image × 32 | 9.9 | 8.7 | 8.8 | 9.4 | 6.8 | 8.9 | 8.5 | 26.2 |
| Speech 10 s × 1 | 8.5 | 10.7 | 11.3 | 7.6 | 8.8 | 7.6 | 11.1 | 42.0 |
| Speech 10 s × 4 | 8.3 | 8.6 | 7.7 | 7.1 | 6.7 | 7.2 | 8.8 | 37.3 |
| Speech 10 s × 16 | 7.8 | 9.9 | 7.5 | 7.2 | 7.7 | 7.0 | 9.1 | 39.6 |
| Speech 10 s × 32 | 8.1 | 10.2 | 7.7 | 7.6 | 7.8 | 7.4 | 10.1 | 41.1 |

[^nan]: The fp16 graphs of ONNX Runtime return NaN instead of the embedding on the GPU, on every input tried; the
    numbers are only of the speed and the memory.

## Run

`examples/bench_example.cpp` (InferOmniDeBERTa, built with `-DOMNI_TIMINGS=ON`) and `bench_onnx.py` (ONNX Runtime
and HF transformers) embed a batch of one input and print one JSON line each; `bench_onnx.py table` makes the tables above from
these lines. The model: the checkpoint with its `onnx/` graphs, converted to fp32, fp16 and q8_0
(see [Convert a checkpoint](../README.md#convert-a-checkpoint)).

```sh
pip install --group bench
cmake -B build -DOMNI_TIMINGS=ON && cmake --build build -j
cmake -B build-cuda -DGGML_CUDA=ON -DOMNI_TIMINGS=ON && cmake --build build-cuda -j
M=OmniDeBERTa-100M-A30M-Embedder

# the inputs: texts of 64 to 1024 tokens, one image, speech clips of 6 to 30 s
python benchmarks/bench_onnx.py inputs --model $M --out bench/inputs

# CPU: 5 rounds of every input and batch size with every weight type of InferOmniDeBERTa, every ONNX graph and HF
# transformers
for r in {1..5}; do
  for i in text_128.txt text_512.txt text_1024.txt image.png speech_10s.wav; do
    for b in 1 4 16 32; do
      for f in fp32 fp16 q8_0; do
        taskset -c 0-7 build/examples/bench_example $M/gguf/$M-$f.gguf bench/inputs/$i cpu --threads 8 --batch $b --repeats 5; sleep 2
      done
      if [ $i$b != text_1024.txt32 ]; then # out of memory
        for v in fp32 fp16 int8 int8-acc4 quantized; do
          taskset -c 0-7 python benchmarks/bench_onnx.py onnx --model $M --input bench/inputs/$i --threads 8 --variant $v --batch $b --repeats 5; sleep 2
        done
      fi
      taskset -c 0-7 python benchmarks/bench_onnx.py hf --model $M --input bench/inputs/$i --threads 8 --batch $b --repeats 5; sleep 2
    done
  done
done 2>bench/cpu.err | tee bench/cpu.jsonl
python benchmarks/bench_onnx.py table --device cpu bench/cpu.jsonl

# GPU: the same, with the GPU memory; no int8-acc4 (accuracy_level is of the CPU)
for r in {1..5}; do
  for i in text_128.txt text_512.txt text_1024.txt image.png speech_10s.wav; do
    for b in 1 4 16 32; do
      for f in fp32 fp16 q8_0; do
        python benchmarks/bench_onnx.py gpu-memory -- build-cuda/examples/bench_example $M/gguf/$M-$f.gguf bench/inputs/$i cuda --batch $b --repeats 5; sleep 2
      done
      if [ $i$b != text_1024.txt32 ]; then # out of memory
        for v in fp32 fp16 int8 quantized; do
          python benchmarks/bench_onnx.py gpu-memory -- python benchmarks/bench_onnx.py onnx --model $M --input bench/inputs/$i --device cuda --variant $v --batch $b --repeats 5; sleep 2
        done
      fi
      python benchmarks/bench_onnx.py gpu-memory -- python benchmarks/bench_onnx.py hf --model $M --input bench/inputs/$i --device cuda --batch $b --repeats 5; sleep 2
    done
  done
done 2>bench/cuda.err | tee bench/cuda.jsonl
python benchmarks/bench_onnx.py table --device cuda bench/cuda.jsonl
```

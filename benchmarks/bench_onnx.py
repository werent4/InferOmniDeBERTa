"""
Speed and memory of InferOmniDeBERTa (examples/bench_example.cpp), ONNX Runtime and HF transformers on the same inputs.

    M=kg/OmniDeBERTa-100M-A30M-Embedder
    # the inputs: texts of 64 to 1024 tokens, one image, speech clips of 6 to 30 s
    python benchmarks/bench_onnx.py inputs --model $M --out bench/inputs
    # one process per input and engine, each prints one JSON line
    python benchmarks/bench_onnx.py onnx --model $M --variant int8 --input bench/inputs/text_256.txt
    python benchmarks/bench_onnx.py hf --model $M --input bench/inputs/speech_10s.wav
    build/examples/bench_example $M/gguf/$(basename $M)-q8_0.gguf bench/inputs/image.png
    # on a GPU (--device cuda / device cuda), wrapped to add the peak GPU memory of the process
    python benchmarks/bench_onnx.py gpu-memory -- build/examples/bench_example $M/gguf/$(basename $M)-fp32.gguf bench/inputs/image.png cuda
    # the tables of benchmarks/README.md from the JSON lines, per device
    python benchmarks/bench_onnx.py table --device cpu bench/*.jsonl

Every run loads a model for the modality of its input only (InferOmniDeBERTa: text + that modality; ONNX: the graph
of that modality), embeds the input once to warm up and then `--repeats` times. It reports the median ms of the whole
call (preprocessing included) and of the forward pass alone (ONNX: session.run; HF: the model with the copies to and
from the device; InferOmniDeBERTa: Results::timings.forward_ms) and of the preprocessing alone (`preprocess_ms`), the
seconds to load, the peak RSS while loading and while running minus the RSS before loading (the peak is reset first,
so imports do not count), and the Pss the loaded model keeps (after the runs, minus the Pss before loading).
`--no-arena` turns the CPU memory arena of ONNX Runtime off.
With ONNX Runtime the preprocessing runs on one torch thread, as InferOmniDeBERTa's does.
`--batch N` embeds N copies of the input in one call (ms, forward_ms: of the whole batch; `table`: per input, a row per
input and batch size). `--dump file.npy` saves the embedding; `compare` prints the cosine of such files with a reference;
`accuracy <dir>` makes the tables of 1 - cosine against HF fp32 on the CPU from the dumps of a directory named
`<device>.<engine>.<variant>.<input>.npy` (`cpu.omnideberta.q8_0.text_64.txt.npy`).
`--variant int8-acc4`: the `_int8` graph (MatMulNBits, 8-bit weights by blocks of 32) with `accuracy_level` = 4, so
that ONNX Runtime quantizes the activations to int8 by the same blocks, as ggml's q8_0; written once next to the graph,
`<graph>_model_int8_acc4.onnx`, before any measurement.
"""
import argparse
import json
import os
import shutil
import statistics
import time
import wave

import numpy as np
from PIL import Image

TEXT_TOKENS = [64, 128, 256, 512, 1024]
SPEECH_SECONDS = [6, 10, 30]
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
POOL = (
    "The city council met on Tuesday evening to discuss the new transportation plan, which would add three bus "
    "lines, extend the tram network to the northern districts and build more than forty kilometers of protected "
    "bicycle lanes over the next five years. Supporters argued that the plan would reduce traffic, cut air "
    "pollution and make it easier for students and older residents to reach schools, hospitals and markets without "
    "a car. Critics, however, pointed out that the budget had already grown twice since the first draft, and that "
    "several neighborhoods had not been consulted before the routes were drawn. A local shop owner said that the "
    "construction of the tram line on her street had lasted almost two years and that many of her customers had "
    "simply stopped coming. The mayor promised that the work would be split into shorter phases, that businesses "
    "would receive temporary support, and that every district would hold a public meeting before any digging "
    "started. Engineers presented maps, cost estimates and travel time simulations, showing that a trip from the "
    "northern suburbs to the central station could become twenty minutes shorter during rush hour. "
)
ONNX_VARIANTS = ["fp32", "fp16", "int8", "int8-acc4", "quantized"]
ROWS = [("omnideberta", "fp32"), ("omnideberta", "fp16"), ("omnideberta", "q8_0")] + \
       [("onnxruntime", v + arena) for v in ONNX_VARIANTS for arena in ("", "-noarena")] + \
       [("hf-pytorch", "fp32")]
ROW_NAMES = {"omnideberta": "InferOmniDeBERTa", "onnxruntime": "ONNX Runtime", "hf-pytorch": "HF transformers"}
VARIANT_NAMES = {"int8": "int8 weight-only", "int8-acc4": "int8 W8A8, accuracy_level 4",
                 "quantized": "int8 W8A8 SmoothQuant"}
VARIANT_NAMES.update({f"{v}-noarena": f"{VARIANT_NAMES.get(v, v)}, no CPU arena" for v in ONNX_VARIANTS})
# the columns of `table`, by precision: InferOmniDeBERTa next to the engines it is compared with
PRECISIONS = [[("omnideberta", "fp32"), ("onnxruntime", "fp32"), ("onnxruntime", "fp32-noarena"), ("hf-pytorch", "fp32")],
              [("omnideberta", "fp16"), ("onnxruntime", "fp16"), ("onnxruntime", "fp16-noarena")],
              [("omnideberta", "q8_0")] + [("onnxruntime", v + arena) for v in ("int8", "int8-acc4", "quantized")
                                           for arena in ("", "-noarena")]]
# the rows of `accuracy`, and what `table` shows, without --all: the weights of InferOmniDeBERTa (fp32, fp16, q8_0), every ONNX graph of the
# checkpoint (q8_0 against the three int8 ones: ggml multiplies the q8_0 weights by q8_0 activations on the CPU) and
# HF transformers
MAIN_ROWS = [("omnideberta", "fp32"), ("omnideberta", "fp16"), ("omnideberta", "q8_0")] + \
            [("onnxruntime", v) for v in ONNX_VARIANTS] + [("hf-pytorch", "fp32")]
COLUMNS = [(f"text_{n}.txt", str(n)) for n in TEXT_TOKENS] + [("image.png", "Image")] + \
          [(f"speech_{s}s.wav", f"Speech {s} s") for s in SPEECH_SECONDS]
# 1 - cosine below this is the rounding of float32: `accuracy` prints it as such
ACCURACY_FLOOR = 1e-8


def memory_mb(field, path="/proc/self/status"):
    # VmRSS now, VmHWM the peak (/proc/self/status); Pss (/proc/self/smaps_rollup); Linux
    with open(path) as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def reset_peak_memory():
    # VmHWM back to the current RSS (Linux >= 4.0)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def load_wav(path):
    # mono 16-bit PCM at 16 kHz
    with wave.open(path, "rb") as f:
        frames = f.readframes(f.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / np.float32(32768.0)


def modality_of(path):
    return "text" if path.endswith(".txt") else "audio" if path.endswith(".wav") else "image"


def make_inputs(args):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model)
    os.makedirs(args.out, exist_ok=True)
    manifest = {}

    # texts of exactly n tokens with the special tokens of the processor (cut from a long text, then shortened by a
    # token while the decoded text tokenizes longer)
    length = lambda text: len(processor(text=[text])["input_ids"][0])
    ids = processor.tokenizer(POOL * (max(TEXT_TOKENS) // 100 + 2), add_special_tokens=False)["input_ids"]
    specials = length("a") - len(processor.tokenizer("a", add_special_tokens=False)["input_ids"])
    for n in TEXT_TOKENS:
        m = n - specials
        while True:
            text = processor.tokenizer.decode(ids[:m]).strip()
            if length(text) <= n:
                break
            m -= 1
        name = f"text_{n}.txt"
        with open(os.path.join(args.out, name), "w") as f:
            f.write(text + "\n")
        manifest[name] = {"modality": "text", "tokens": length(text)}

    shutil.copy(os.path.join(ASSETS, "cats.png"), os.path.join(args.out, "image.png"))
    manifest["image.png"] = {"modality": "image", "source": "cats.png 640x480"}

    speech = np.concatenate([load_wav(os.path.join(ASSETS, name)) for name in ("speech.wav", "supervisor.wav")])
    for s in SPEECH_SECONDS:
        samples = np.tile(speech, s * 16000 // len(speech) + 1)[: s * 16000]
        name = f"speech_{s}s.wav"
        with wave.open(os.path.join(args.out, name), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(np.clip(np.round(samples * 32768.0), -32768, 32767).astype("<i2").tobytes())
        manifest[name] = {"modality": "audio", "seconds": s}

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=4)
    print(json.dumps(manifest))


def bench(args, engine, variant, load):
    # the processor (tokenizer, image and audio preprocessing) is loaded after the baseline, as InferOmniDeBERTa loads
    # its tokenizer in Model::load: its memory counts for both
    from transformers import AutoProcessor

    modality = modality_of(args.input)
    if modality == "text":
        with open(args.input) as f:
            text = f.read().strip()
    elif modality == "image":
        image = Image.open(args.input)
        image.load()
    else:
        clip = load_wav(args.input)

    reset_peak_memory()
    rss_base, pss_base = memory_mb("VmRSS"), memory_mb("Pss", "/proc/self/smaps_rollup")
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    if modality == "text":
        inputs = dict(text=[text] * args.batch)
    elif modality == "image":
        inputs = dict(text=[processor.image_token] * args.batch, images=[image] * args.batch)  # the processor converts to RGB
    else:
        inputs = dict(text=[processor.audio_token] * args.batch, audio=[clip] * args.batch)
    embed = load(processor, modality)
    load_s = time.perf_counter() - start
    load_peak = memory_mb("VmHWM") - rss_base

    reset_peak_memory()
    embedding, _, _ = embed(inputs)  # warm-up
    total, forward, preprocess = [], [], []
    for _ in range(args.repeats):
        start = time.perf_counter()
        embedding, forward_ms, preprocess_ms = embed(inputs)
        total.append((time.perf_counter() - start) * 1000.0)
        forward.append(forward_ms)
        preprocess.append(preprocess_ms)
    run_peak = memory_mb("VmHWM") - rss_base
    steady = memory_mb("Pss", "/proc/self/smaps_rollup") - pss_base

    if args.dump:
        np.save(args.dump, embedding[:1].astype(np.float32))
    print(json.dumps({"engine": engine, "variant": variant, "device": args.device, "threads": args.threads,
                      "batch": args.batch, "input": os.path.basename(args.input), "ms": round(statistics.median(total), 1),
                      "forward_ms": round(statistics.median(forward), 1),
                      "preprocess_ms": round(statistics.median(preprocess), 2), "load_s": round(load_s, 2),
                      "load_peak_mb": round(load_peak), "run_peak_mb": round(run_peak), "steady_mb": round(steady)}))


def varint(b, i):
    # a protobuf varint at b[i]: (value, end)
    value = shift = 0
    while True:
        c = b[i]
        i += 1
        value |= (c & 0x7F) << shift
        if c < 0x80:
            return value, i
        shift += 7


def enc_varint(value):
    out = bytearray()
    while True:
        c = value & 0x7F
        value >>= 7
        if not value:
            out.append(c)
            return bytes(out)
        out.append(c | 0x80)


def proto_fields(b, start, end):
    # the fields of a protobuf message in b[start:end]: (field, wire type, start of the key, start of the value, end)
    i = start
    while i < end:
        key_start = i
        key, i = varint(b, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _, j = varint(b, i)
        elif wire == 2:
            n, i = varint(b, i)
            j = i + n
        elif wire == 1:
            j = i + 8
        elif wire == 5:
            j = i + 4
        else:
            raise ValueError(f"protobuf wire type {wire}")
        yield field, wire, key_start, i, j
        i = j


def proto_bytes(field, payload):
    return enc_varint(field << 3 | 2) + enc_varint(len(payload)) + payload


def add_accuracy_level(src, dst, level):
    # a copy of the ONNX model src with the attribute accuracy_level = level on every com.microsoft MatMulNBits node
    # that has none (the lowest precision of its activations; 4: int8, by the blocks of the weights), everything else
    # byte for byte; raw protobuf: ModelProto.graph (7) -> GraphProto.node (1) -> NodeProto op_type (4), domain (7),
    # attribute (5) -> AttributeProto name (1), i (3), type (20, INT = 2)
    import mmap

    attribute = proto_bytes(1, b"accuracy_level") + enc_varint(3 << 3) + enc_varint(level) + enc_varint(20 << 3) + enc_varint(2)
    attribute = proto_bytes(5, attribute)
    with open(src, "rb") as f:
        b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    changed = 0
    with open(dst + ".tmp", "wb") as out:
        for field, wire, key_start, start, end in proto_fields(b, 0, len(b)):
            if field != 7 or wire != 2:
                out.write(b[key_start:end])
                continue
            graph = []
            for g_field, _, g_key_start, g_start, g_end in proto_fields(b, start, end):
                if g_field != 1:
                    graph.append(b[g_key_start:g_end])
                    continue
                op = domain = ""
                has_level = False
                for n_field, _, _, n_start, n_end in proto_fields(b, g_start, g_end):
                    if n_field == 4:
                        op = b[n_start:n_end].decode()
                    elif n_field == 7:
                        domain = b[n_start:n_end].decode()
                    elif n_field == 5:
                        has_level |= any(a_field == 1 and b[a_start:a_end] == b"accuracy_level"
                                         for a_field, _, _, a_start, a_end in proto_fields(b, n_start, n_end))
                if op == "MatMulNBits" and domain == "com.microsoft" and not has_level:
                    graph.append(proto_bytes(1, b[g_start:g_end] + attribute))
                    changed += 1
                else:
                    graph.append(b[g_key_start:g_end])
            out.write(proto_bytes(7, b"".join(graph)))
    b.close()
    if not changed:
        os.remove(dst + ".tmp")
        raise SystemExit(f"{src} has no MatMulNBits node without accuracy_level")
    os.replace(dst + ".tmp", dst)


def run_onnx(args):
    import onnxruntime as ort
    import torch

    # the Python preprocessing (torch for the audio features) on one thread, as InferOmniDeBERTa preprocesses on one:
    # with more, it competes with the spinning intra-op threads of ONNX Runtime for the same cores
    torch.set_num_threads(1)

    # int8-acc4: the int8 graph with accuracy_level = 4, written once next to it, before any measurement
    graph = {"text": "text", "image": "vision", "audio": "audio"}[modality_of(args.input)]
    suffix = {"fp32": "", "int8-acc4": "_int8_acc4"}.get(args.variant, f"_{args.variant}")
    path = os.path.join(args.model, "onnx", f"{graph}_model{suffix}.onnx")
    if args.variant == "int8-acc4" and not os.path.exists(path):
        add_accuracy_level(os.path.join(args.model, "onnx", f"{graph}_model_int8.onnx"), path, 4)

    def load(processor, modality):
        options = ort.SessionOptions()
        if args.threads:
            options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = not args.no_arena
        # the memory arenas grow by what is requested (kSameAsRequested), not by powers of two (the default), on the GPU
        # and on the CPU, where only an allocator of the environment takes the setting
        if not args.no_arena:
            cpu = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
            ort.create_and_register_allocator(cpu, ort.OrtArenaCfg({"arena_extend_strategy": 1}))
            options.add_session_config_entry("session.use_env_allocators", "1")
        cuda = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
        providers = [cuda, "CPUExecutionProvider"] if args.device == "cuda" else ["CPUExecutionProvider"]
        session = ort.InferenceSession(path, options, providers=providers)
        if args.device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
            raise SystemExit("ONNX Runtime has no CUDA provider (pip install onnxruntime-gpu)")
        dtypes = {"tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(float)": np.float32,
                  "tensor(float16)": np.float16, "tensor(bool)": np.bool_}

        def embed(inputs):
            # (embedding, ms of session.run alone, ms of the processor)
            start = time.perf_counter()
            encoded = processor(**inputs, return_tensors="np")
            preprocess_ms = (time.perf_counter() - start) * 1000.0
            feed = {node.name: np.asarray(encoded[node.name]).astype(dtypes[node.type]) for node in session.get_inputs()}
            start = time.perf_counter()
            embedding = session.run(["sentence_embedding"], feed)[0]
            forward_ms = (time.perf_counter() - start) * 1000.0
            return embedding.astype(np.float32), forward_ms, preprocess_ms

        return embed

    bench(args, "onnxruntime", args.variant + ("-noarena" if args.no_arena else ""), load)


def run_hf(args):
    import torch
    from transformers import AutoModel

    if args.threads:
        torch.set_num_threads(args.threads)

    def load(processor, modality):
        model = AutoModel.from_pretrained(args.model, dtype=torch.float32).to(args.device).eval()

        def embed(inputs):
            # (embedding, ms of the forward pass: inputs to the device, the model, the embedding back; ms of the processor)
            start = time.perf_counter()
            encoded = processor(**inputs, return_tensors="pt")
            preprocess_ms = (time.perf_counter() - start) * 1000.0
            start = time.perf_counter()
            with torch.inference_mode():
                embedding = model(**encoded.to(args.device)).pooler_output.float().cpu().numpy()
            return embedding, (time.perf_counter() - start) * 1000.0, preprocess_ms

        return embed

    bench(args, "hf-pytorch", "fp32", load)


def run_compare(args):
    reference = np.load(args.reference).astype(np.float64).reshape(-1)
    for path in args.runs:
        got = np.load(path).astype(np.float64).reshape(-1)
        print(f"{os.path.basename(path):40} {got @ reference / (np.linalg.norm(got) * np.linalg.norm(reference)):.6f}")


def run_gpu_memory(args):
    # runs the command, polls nvidia-smi for the GPU memory of its process and adds the peak ("vram_mb", CUDA context
    # included) to every JSON line it prints
    import subprocess
    import threading

    command = args.command_line[1:] if args.command_line[:1] == ["--"] else args.command_line
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    peak = [0]

    def poll():
        while process.poll() is None:
            query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout
            for line in query.splitlines():
                pid, used = (field.strip() for field in line.split(","))
                if pid == str(process.pid) and used.isdigit():
                    peak[0] = max(peak[0], int(used))
            time.sleep(0.05)

    poller = threading.Thread(target=poll)
    poller.start()
    out = process.stdout.read()
    process.wait()
    poller.join()
    for line in out.splitlines():
        if line.startswith("{"):
            result = json.loads(line)
            result["vram_mb"] = peak[0]
            line = json.dumps(result)
        print(line)
    raise SystemExit(process.returncode)


def run_table(args):
    # a row per input and batch size, a column per engine and weights; the runs of a cell (several rounds): the median of
    # every number
    runs = {}
    for path in args.files:
        with open(path) as f:
            for line in f:
                if line.startswith("{"):
                    r = json.loads(line)
                    if r["device"] == args.device and r["engine"] not in args.exclude:
                        r["ms_per_input"] = r["ms"] / r.get("batch", 1)
                        r["forward_ms_per_input"] = r["forward_ms"] / r.get("batch", 1)
                        if "load_peak_mb" in r:
                            r["peak_mb"] = max(r["load_peak_mb"], r["run_peak_mb"])
                        runs.setdefault((r["engine"], r["variant"], r["input"], r.get("batch", 1)), []).append(r)
    if not runs:
        raise SystemExit(f"no runs on {args.device}")
    # the configurations and the cells this device ran
    shown = ROWS if args.all else MAIN_ROWS
    columns = [c for group in PRECISIONS for c in group if c in shown and any(key[:2] == c for key in runs)]
    batches = sorted({key[3] for key in runs})
    rows = [(name, label if label[0].isalpha() else f"Text {label}", batch) for name, label in COLUMNS
            for batch in batches if any(key[2:] == (name, batch) for key in runs)]

    def table(title, key, fmt):
        print(f"{title}\n")
        print("| Input × batch | " + " | ".join(f"{ROW_NAMES[e]}<br>{VARIANT_NAMES.get(v, v)}" for e, v in columns) + " |")
        print("|---|" + "---|" * len(columns))
        for name, label, batch in rows:
            cells = []
            for engine, variant in columns:
                rounds = [r[key] for r in runs.get((engine, variant, name, batch), []) if key in r]
                cells.append(fmt.format(statistics.median(rounds)) if rounds else "—")
            print(f"| {label} × {batch} | " + " | ".join(cells) + " |")
        print()

    counts = [len(rounds) for rounds in runs.values()]
    print(f"rounds per cell: {min(counts)} to {max(counts)}\n")
    table(f"Milliseconds per input, whole call ({args.device})", "ms_per_input", "{:.1f}")
    table(f"Milliseconds per input, forward pass of the graph only ({args.device})", "forward_ms_per_input", "{:.1f}")
    table(f"RAM the loaded model keeps ({args.device}, MiB)", "steady_mb", "{:.0f}")
    table(f"Peak RAM, loading and running ({args.device}, MiB)", "peak_mb", "{:.0f}")
    if any("vram_mb" in r for rounds in runs.values() for r in rounds):
        table(f"GPU memory of the process ({args.device}, MiB, CUDA context included)", "vram_mb", "{:.0f}")


def run_accuracy(args):
    # the embeddings of a directory, <device>.<engine>.<variant>.<input>.npy (--dump of the runs), against those of HF
    # transformers fp32 on the CPU: 1 - cosine, one table per device
    dumps = {}
    for file in os.listdir(args.dir):
        parts = file[:-len(".npy")].split(".", 3) if file.endswith(".npy") else []
        if len(parts) == 4:
            device, engine, variant, name = parts
            dumps[(device, engine, variant, name)] = np.load(os.path.join(args.dir, file)).astype(np.float64).reshape(-1)
    rows = ROWS if args.all else MAIN_ROWS
    for device in ("cpu", "cuda"):
        if not any(key[0] == device for key in dumps):
            continue
        print(f"1 - cosine against HF transformers fp32 on the CPU ({device})\n")
        print("| Engine | Weights | " + " | ".join(label for _, label in COLUMNS) + " |")
        print("|---|---|" + "---|" * len(COLUMNS))
        # the rows this device ran, the reference itself left out
        device_rows = [(e, v) for e, v in rows if (device, e, v) != ("cpu", "hf-pytorch", "fp32")
                       and any((device, e, v, name) in dumps for name, _ in COLUMNS)]
        distances = {}
        for engine, variant in device_rows:
            for name, _ in COLUMNS:
                got, reference = dumps.get((device, engine, variant, name)), dumps.get(("cpu", "hf-pytorch", "fp32", name))
                if got is not None and reference is not None:
                    # float rounding gives -2e-16 for equal embeddings; NaN stays NaN
                    cosine = got @ reference / (np.linalg.norm(got) * np.linalg.norm(reference))
                    distances[(engine, variant, name)] = abs(1.0 - cosine)
        # below 1e-8 is the rounding of float32: all of it ties at 1e-8; NaN is a broken output, never the best
        best = {name: min((max(d, ACCURACY_FLOOR) for (_, _, n), d in distances.items() if n == name and not np.isnan(d)),
                          default=None) for name, _ in COLUMNS}
        for engine, variant in device_rows:
            cells = []
            for name, _ in COLUMNS:
                d = distances.get((engine, variant, name))
                cell = "—" if d is None else "NaN" if np.isnan(d) else "< 1e-8" if d < ACCURACY_FLOOR else f"{d:.1e}"
                cells.append(f"**{cell}**" if d is not None and max(d, ACCURACY_FLOOR) == best[name] else cell)
            print(f"| {ROW_NAMES[engine]} | {VARIANT_NAMES.get(variant, variant)} | " + " | ".join(cells) + " |")
        print()


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
commands = parser.add_subparsers(dest="command", required=True)
inputs_parser = commands.add_parser("inputs")
inputs_parser.add_argument("--model", required=True)
inputs_parser.add_argument("--out", default="bench/inputs")
for name in ("onnx", "hf"):
    command = commands.add_parser(name)
    command.add_argument("--model", required=True)
    command.add_argument("--input", required=True, help="a .txt text, an image or a .wav clip")
    command.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    command.add_argument("--threads", type=int, default=0, help="0: the runtime's default")
    command.add_argument("--repeats", type=int, default=20)
    command.add_argument("--batch", type=int, default=1, help="copies of the input in one call")
    command.add_argument("--dump", default="", help="save the embedding to this .npy")
    if name == "onnx":
        command.add_argument("--variant", choices=ONNX_VARIANTS, default="fp32",
                             help="int8-acc4: the int8 graph with accuracy_level = 4, written next to it on first use")
        command.add_argument("--no-arena", action="store_true", help="enable_cpu_mem_arena = False")
compare_parser = commands.add_parser("compare")
compare_parser.add_argument("--reference", required=True, help="the reference embedding (.npy)")
compare_parser.add_argument("runs", nargs="+", help="embeddings to compare (.npy)")
table_parser = commands.add_parser("table")
table_parser.add_argument("--device", default="cpu", help="the runs of this device")
table_parser.add_argument("--all", action="store_true", help="every variant: also the runs without the CPU arena")
table_parser.add_argument("--exclude", nargs="*", default=[], help="engines to leave out (omnideberta, onnxruntime, hf-pytorch)")
table_parser.add_argument("files", nargs="+", help="files with the JSON lines of the runs")
accuracy_parser = commands.add_parser("accuracy", help="1 - cosine of the dumped embeddings against HF fp32 on the CPU")
accuracy_parser.add_argument("--all", action="store_true", help="every variant: also the runs without the CPU arena")
accuracy_parser.add_argument("dir", help="the embeddings, <device>.<engine>.<variant>.<input>.npy")
gpu_parser = commands.add_parser("gpu-memory", help="run a command and add the peak GPU memory of its process")
gpu_parser.add_argument("command_line", nargs=argparse.REMAINDER, help="-- <command> [args]")
args = parser.parse_args()

{"inputs": make_inputs, "onnx": run_onnx, "hf": run_hf, "compare": run_compare, "table": run_table,
 "accuracy": run_accuracy, "gpu-memory": run_gpu_memory}[args.command](args)

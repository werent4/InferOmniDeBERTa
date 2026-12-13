"""
Speed and memory of OmniDeBERTa.cpp (examples/bench_example.cpp), ONNX Runtime and HF transformers on the same inputs.

    M=kg/OmniDeBERTa-100M-A30M-Embedder
    # the inputs: texts of 64 to 1024 tokens, one image, speech clips of 6 to 30 s
    python benchmarks/bench_onnx.py inputs --model $M --out bench/inputs
    # one process per input and engine, each prints one JSON line
    python benchmarks/bench_onnx.py onnx --model $M --variant int8 --input bench/inputs/text_256.txt
    python benchmarks/bench_onnx.py hf --model $M --input bench/inputs/speech_10s.wav
    build/examples/bench_example $M bench/inputs/image.png --ftype q8_0
    # on a GPU (--device cuda / device cuda), wrapped to add the peak GPU memory of the process
    python benchmarks/bench_onnx.py gpu-memory -- build/examples/bench_example $M bench/inputs/image.png cuda
    # the tables of benchmarks/README.md from the JSON lines, per device
    python benchmarks/bench_onnx.py table --device cpu bench/*.jsonl

Every run loads a model for the modality of its input only (OmniDeBERTa.cpp: text + that modality; ONNX: the graph
of that modality), embeds the input once to warm up and then `--repeats` times. It reports the median ms of the whole
call (preprocessing included) and of the forward pass alone (ONNX: session.run; HF: the model with the copies to and
from the device; OmniDeBERTa.cpp: Results::timings.forward_ms) and of the preprocessing alone (`preprocess_ms`), the
seconds to load, the peak RSS while loading and while running minus the RSS before loading (the peak is reset first,
so imports do not count), and the Pss the loaded model keeps (after the runs, minus the Pss before loading).
`--no-arena` turns the CPU memory arena of ONNX Runtime off.
With ONNX Runtime the preprocessing runs on one torch thread, as OmniDeBERTa.cpp's does.
`--batch N` embeds N copies of the input in one call (ms, forward_ms: of the whole batch); `table --batch N` takes the
runs of that batch size. `--dump file.npy` saves the embedding; `compare` prints the cosine of such files with a reference.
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
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "assets")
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
ROWS = [("omnideberta", "fp32"), ("omnideberta", "fp16"), ("omnideberta", "q8_0")] + \
       [("onnxruntime", v + arena) for v in ("fp32", "fp16", "int8", "quantized") for arena in ("", "-noarena")] + \
       [("hf-pytorch", "fp32")]
ROW_NAMES = {"omnideberta": "**OmniDeBERTa.cpp**", "onnxruntime": "ONNX Runtime", "hf-pytorch": "HF transformers"}
VARIANT_NAMES = {"int8": "int8 weight-only", "quantized": "int8 W8A8 SmoothQuant"}
VARIANT_NAMES.update({f"{v}-noarena": f"{VARIANT_NAMES.get(v, v)}, no CPU arena" for v in ("fp32", "fp16", "int8", "quantized")})
# the rows of the tables without --all: the weights of OmniDeBERTa.cpp (fp32, fp16, q8_0) and their ONNX counterparts,
# q8_0 against the W8A8 graph (ggml multiplies the q8_0 weights by q8_0 activations on the CPU)
MAIN_ROWS = [("omnideberta", "fp32"), ("omnideberta", "fp16"), ("omnideberta", "q8_0"),
             ("onnxruntime", "fp32"), ("onnxruntime", "fp16"), ("onnxruntime", "quantized"), ("hf-pytorch", "fp32")]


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

    # speech: the two clips one after the other, repeated and cut to s seconds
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
    # the processor (tokenizer, image and audio preprocessing) is loaded after the baseline, as OmniDeBERTa.cpp loads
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


def run_onnx(args):
    import onnxruntime as ort
    import torch

    # the Python preprocessing (torch for the audio features) on one thread, as OmniDeBERTa.cpp preprocesses on one:
    # with more, it competes with the spinning intra-op threads of ONNX Runtime for the same cores
    torch.set_num_threads(1)

    def load(processor, modality):
        options = ort.SessionOptions()
        if args.threads:
            options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = not args.no_arena
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" else ["CPUExecutionProvider"]
        graph = {"text": "text", "image": "vision", "audio": "audio"}[modality]
        suffix = "" if args.variant == "fp32" else f"_{args.variant}"
        session = ort.InferenceSession(os.path.join(args.model, "onnx", f"{graph}_model{suffix}.onnx"), options, providers=providers)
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
    # the runs of one engine, variant and input (several rounds): the median of every number
    runs = {}
    for path in args.files:
        with open(path) as f:
            for line in f:
                if line.startswith("{"):
                    r = json.loads(line)
                    if r["device"] == args.device and r.get("batch", 1) == args.batch and r["engine"] not in args.exclude:
                        runs.setdefault((r["engine"], r["variant"], r["input"]), []).append(r)
    results = {}
    for key, rounds in runs.items():
        merged = dict(rounds[0])
        for field, value in rounds[0].items():
            if isinstance(value, (int, float)) and field not in ("threads", "batch"):
                merged[field] = statistics.median(r[field] for r in rounds if field in r)
        merged["rounds"] = len(rounds)
        results[key] = merged
    rows = ROWS if args.all else MAIN_ROWS
    columns = [(f"text_{n}.txt", str(n)) for n in TEXT_TOKENS] + [("image.png", "Image")] + \
              [(f"speech_{s}s.wav", f"Speech {s} s") for s in SPEECH_SECONDS]

    def table(title, key, fmt):
        print(f"{title}\n")
        print("| Engine | Weights | " + " | ".join(label for _, label in columns) + " |")
        print("|---|---|" + "---|" * len(columns))
        best = {}
        for name, _ in columns:
            values = [results[(e, v, name)][key] for e, v in rows if key in results.get((e, v, name), {})]
            best[name] = min(values) if values else None
        for engine, variant in rows:
            if not any((engine, variant, name) in results for name, _ in columns):
                continue  # a configuration this device did not run
            cells = []
            for name, _ in columns:
                r = results.get((engine, variant, name))
                cell = "—" if r is None or key not in r else fmt.format(r[key])
                cells.append(f"**{cell}**" if cell != "—" and r[key] == best[name] else cell)
            print(f"| {ROW_NAMES[engine]} | {VARIANT_NAMES.get(variant, variant)} | " + " | ".join(cells) + " |")
        print()

    for r in results.values():
        if "load_peak_mb" in r:
            r["peak_mb"] = max(r["load_peak_mb"], r["run_peak_mb"])
    print(f"rounds per cell: {min(r['rounds'] for r in results.values())} to {max(r['rounds'] for r in results.values())}\n")
    table(f"Milliseconds per input, whole call ({args.device})", "ms", "{:.1f}")
    table(f"Milliseconds per input, forward pass of the graph only ({args.device})", "forward_ms", "{:.1f}")
    table(f"RAM the loaded model keeps ({args.device}, MiB)", "steady_mb", "{:.0f}")
    table(f"Peak RAM, loading and running ({args.device}, MiB)", "peak_mb", "{:.0f}")
    if any("vram_mb" in r for r in results.values()):
        table(f"GPU memory of the process ({args.device}, MiB, CUDA context included)", "vram_mb", "{:.0f}")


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
        command.add_argument("--variant", choices=["fp32", "fp16", "int8", "quantized"], default="fp32")
        command.add_argument("--no-arena", action="store_true", help="enable_cpu_mem_arena = False")
compare_parser = commands.add_parser("compare")
compare_parser.add_argument("--reference", required=True, help="the reference embedding (.npy)")
compare_parser.add_argument("runs", nargs="+", help="embeddings to compare (.npy)")
table_parser = commands.add_parser("table")
table_parser.add_argument("--device", default="cpu", help="the runs of this device")
table_parser.add_argument("--batch", type=int, default=1, help="the runs of this batch size")
table_parser.add_argument("--all", action="store_true",
                          help="every variant: also the int8 weight-only graphs and the runs without the CPU arena")
table_parser.add_argument("--exclude", nargs="*", default=[], help="engines to leave out (omnideberta, onnxruntime, hf-pytorch)")
table_parser.add_argument("files", nargs="+", help="files with the JSON lines of the runs")
gpu_parser = commands.add_parser("gpu-memory", help="run a command and add the peak GPU memory of its process")
gpu_parser.add_argument("command_line", nargs=argparse.REMAINDER, help="-- <command> [args]")
args = parser.parse_args()

{"inputs": make_inputs, "onnx": run_onnx, "hf": run_hf, "compare": run_compare, "table": run_table,
 "gpu-memory": run_gpu_memory}[args.command](args)

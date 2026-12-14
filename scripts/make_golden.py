"""
The golden embeddings of tests/test_golden.py: HF transformers (PyTorch, fp32) on fixed inputs, with the GGUF file the
tests compare against them pinned by its Hugging Face revision and SHA-256.

    pip install --group convert   # pip 25.1+
    python scripts/make_golden.py --repo knowledgator/OmniDeBERTa-100M-A30M-Embedder

Without --revision it takes the current commit of the repo's main branch. The output, by default
tests/golden/<model name>.json, holds the repo, the revision, the GGUF file, its SHA-256 and omnideberta.format_version,
the inputs (a sample is a list of parts: a text, {"image": <file>} or {"audio": <file>}, the files from
examples/assets) and the embedding of every input.
"""
import argparse
import hashlib
import json
import os
import wave

import gguf
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image
from transformers import AutoModel, AutoProcessor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ASSETS = os.path.join(ROOT, "examples", "assets")
INPUTS = {
    "text": ["two cats on a blanket"],
    "image": [{"image": "cats.png"}],
    "audio": [{"audio": "speech.wav"}],
    "mixed": ["Look at this", {"image": "cats.png"}, "and listen to this", {"audio": "speech.wav"}],
}

parser = argparse.ArgumentParser()
parser.add_argument("--repo", required=True, help="the Hugging Face repo of the model")
parser.add_argument("--revision", default=None, help="default: the current commit of main")
parser.add_argument("--ftype", default="fp32", help="the GGUF file the tests use: gguf/<model name>-<ftype>.gguf")
parser.add_argument("--outfile", default=None, help="default: tests/golden/<model name>.json")
args = parser.parse_args()


def load_wav(path):
    # mono 16-bit PCM at 16 kHz
    with wave.open(path, "rb") as f:
        frames = f.readframes(f.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / np.float32(32768.0)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def embed(model, processor, sample):
    # the parts in order: the media go where their placeholders are in the text, as the C++ preprocessor puts them
    text, images, clips = "", [], []
    for part in sample:
        if isinstance(part, str):
            text += part
        elif "image" in part:
            text += processor.image_token
            images.append(Image.open(os.path.join(ASSETS, part["image"])))
        else:
            text += processor.audio_token
            clips.append(load_wav(os.path.join(ASSETS, part["audio"])))
    encoded = processor(text=[text], images=images or None, audio=clips or None, return_tensors="pt")
    with torch.inference_mode():
        return model(**encoded).pooler_output.float().numpy()[0]


name = args.repo.split("/")[-1]
revision = args.revision or HfApi().model_info(args.repo).sha
model_dir = snapshot_download(args.repo, revision=revision, ignore_patterns=["gguf/*", "onnx/*"])
gguf_file = f"gguf/{name}-{args.ftype}.gguf"
gguf_path = hf_hub_download(args.repo, gguf_file, revision=revision)

processor = AutoProcessor.from_pretrained(model_dir)
model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).eval()
embeddings = {key: embed(model, processor, sample) for key, sample in INPUTS.items()}

golden = {
    "repo": args.repo,
    "revision": revision,
    "file": gguf_file,
    "sha256": sha256(gguf_path),
    "format_version": int(gguf.GGUFReader(gguf_path).get_field("omnideberta.format_version").contents()),
    "inputs": INPUTS,
}
# one line per embedding; str of a float32 is the shortest text that reads back to the same float32
lines = json.dumps(golden, indent=2)[:-2] + ',\n  "embeddings": {\n'
lines += ",\n".join(f'    "{key}": [{", ".join(str(x) for x in e)}]' for key, e in embeddings.items())
lines += "\n  }\n}\n"

outfile = args.outfile or os.path.join(ROOT, "tests", "golden", f"{name}.json")
os.makedirs(os.path.dirname(outfile), exist_ok=True)
with open(outfile, "w") as f:
    f.write(lines)
print(f"{outfile}: {args.repo}@{revision}, {gguf_file}, {len(embeddings)} embeddings")

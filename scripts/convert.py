import os
import json
import argparse

import numpy as np
import gguf
from safetensors import safe_open
from tokenizers import Tokenizer

# Converts an OmniDeBERTa checkpoint (an HF model directory) into one GGUF file with everything the C++ library loads:
#   tensors                           the names of model.safetensors without "model.": embeddings.*, encoder.*,
#                                     pooler.*, lm_head.* (decoder tied to word_embeddings), segment_query.* /
#                                     segment_key.* / segment_box.*
#   general.architecture              omnideberta
#   general.name, general.file_type   the checkpoint directory; 0 all f32, 1 matrices f16, 7 matrices q8_0
#   omnideberta.format_version        FORMAT_VERSION
#   omnideberta.config                config.json, "modalities" set to the exported ones
#   omnideberta.processor_config      processor_config.json
#   omnideberta.generation_config     generation_config.json, only in the checkpoints with it
#   omnideberta.tokenizer             tokenizer.json
#   omnideberta.word_keys             the word of every token for the repetition penalty of the generation (HF
#                                     word_keys), only with lm_head
#
# --ftype fp16 / q8_0 converts only the 2-D weights of the linear layers and word_embeddings (mul_mat / get_rows);
# everything else stays f32: biases, norms, conv kernels, and the embedding tables used elementwise
# (rel_embeddings goes through ggml_norm, which takes f32 only).

# omni::FORMAT_VERSION in include/omnideberta.h
FORMAT_VERSION = 1
FTYPES = {
    "fp32": gguf.LlamaFileType.ALL_F32,
    "fp16": gguf.LlamaFileType.MOSTLY_F16,
    "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
}
QK8_0 = 32  # values per q8_0 block

KEEP_F32 = ("rel_embeddings", "row_embeddings", "column_embeddings", "modality_embeddings")
EXPORTED = ("model.embeddings.", "model.encoder.", "model.pooler.", "lm_head.", "segment_query.", "segment_key.", "segment_box.")

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="the HF model directory")
parser.add_argument("--ftype", choices=list(FTYPES), default="fp32")
parser.add_argument("--modalities", default=None,
                    help="comma-separated modalities to export, text always (default: all of config.json)")
parser.add_argument("--outfile", default=None, help="default: <model>/gguf/<model name>-<ftype>.gguf")
args = parser.parse_args()


def fail(message):
    raise SystemExit(f"convert.py: {message}")


def read_text(name):
    with open(os.path.join(args.model, name), encoding="utf-8") as f:
        return f.read()


model_name = os.path.basename(os.path.normpath(args.model))
outfile = args.outfile or os.path.join(args.model, "gguf", f"{model_name}-{args.ftype}.gguf")

config = json.loads(read_text("config.json"))
if config.get("model_type") != "omni_deberta":
    fail(f"{args.model}/config.json has model_type {config.get('model_type')!r}, expected 'omni_deberta'")

# the C++ backbone implements the released configuration only
if not config.get("relative_attention", True):
    fail("relative_attention=False is not supported")
if not config.get("share_att_key", True):
    fail("share_att_key=False (separate position projections) is not supported")
if config.get("position_biased_input", False):
    fail("position_biased_input=True is not supported")
if "layer_norm" not in config.get("norm_rel_ebd", "none"):
    fail("norm_rel_ebd without layer_norm is not supported")

# weights of a modality the file is not built for are skipped, as transformers does when loading; the config in the
# file lists the exported modalities, so the library loads them by default
model_modalities = config.get("modalities", ["text", "image", "audio"])
modalities = model_modalities if args.modalities is None else ["text"] + [m for m in args.modalities.split(",") if m != "text"]
missing = [m for m in modalities if m not in model_modalities]
if missing:
    fail(f"the model has no {missing} modality (config.json: {model_modalities})")
config["modalities"] = modalities
print(f"Modalities: {modalities}")
SKIP = []
if "image" not in modalities:
    SKIP += ["embeddings.image_stem.", ".image_intermediate.", ".image_output.", "segment_"]
if "audio" not in modalities:
    SKIP += ["embeddings.audio_stem.", ".audio_intermediate.", ".audio_output."]


def tensor_type(name, data):
    if args.ftype == "fp32" or data.ndim != 2 or not name.endswith(".weight") or any(keep in name for keep in KEEP_F32):
        return gguf.GGMLQuantizationType.F32
    if args.ftype == "q8_0":
        if data.shape[-1] % QK8_0 == 0:
            return gguf.GGMLQuantizationType.Q8_0
        print(f"  {name}: row of {data.shape[-1]} is not a multiple of {QK8_0}, kept f16")
    return gguf.GGMLQuantizationType.F16


print(f"Loading {args.model}...")
checkpoint = safe_open(os.path.join(args.model, "model.safetensors"), framework="pt")

os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)
writer = gguf.GGUFWriter(outfile, "omnideberta")
writer.add_name(model_name)
writer.add_file_type(FTYPES[args.ftype])
writer.add_uint32("omnideberta.format_version", FORMAT_VERSION)
writer.add_string("omnideberta.config", json.dumps(config))
writer.add_string("omnideberta.processor_config", read_text("processor_config.json"))
if os.path.exists(os.path.join(args.model, "generation_config.json")):
    writer.add_string("omnideberta.generation_config", read_text("generation_config.json"))
writer.add_string("omnideberta.tokenizer", read_text("tokenizer.json"))

n_tensors = 0
for full_name in checkpoint.keys():
    if not full_name.startswith(EXPORTED):
        continue
    name = full_name[len("model."):] if full_name.startswith("model.") else full_name
    if any(skip in name for skip in SKIP):
        print(f"  SKIP {name}")
        continue

    data = checkpoint.get_tensor(full_name).float().numpy()
    if data.ndim == 0:
        data = data.reshape(1)
    qtype = tensor_type(name, data)
    if qtype == gguf.GGMLQuantizationType.Q8_0:
        writer.add_tensor(name, gguf.quants.quantize(data, qtype), raw_dtype=qtype)
    elif qtype == gguf.GGMLQuantizationType.F16:
        writer.add_tensor(name, data.astype(np.float16))
    else:
        writer.add_tensor(name, data.astype(np.float32))
    print(f"  {name}: {list(data.shape)} {qtype.name.lower()}")
    n_tensors += 1

# repetition penalty of the mask-predict generation: the word of every token (HF word_keys)
if any(name.startswith("lm_head.") for name in checkpoint.keys()):
    tokenizer = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    index, word_keys = {}, []
    for token_id in range(config["vocab_size"]):
        word = (tokenizer.id_to_token(token_id) or "").lstrip("▁").lower()
        word_keys.append(index.setdefault(word, len(index)) if sum(c.isalnum() for c in word) >= 2 else -1)
    writer.add_array("omnideberta.word_keys", word_keys)
    print(f"word_keys: {len(word_keys)} ids")

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
print(f"{n_tensors} tensors written to {outfile}")

unexported = [name for name in checkpoint.keys() if not name.startswith(EXPORTED)]
if unexported:
    print(f"not exported: {unexported}")

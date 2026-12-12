import struct
import os
import json
import argparse

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

# Converts an OmniDeBERTa checkpoint (config.json + model.safetensors) to the GLiX ggml format:
#   <model>/gguf/ggml-encoder_model-<fp32|fp16|q8_0>.bin   embeddings (+ image / audio stems), encoder (+ experts)
#   <model>/gguf/ggml-pooler-<fp32|fp16|q8_0>.bin          sequence embedding projection (pooler_output)
#   <model>/gguf/ggml-lm_head-<fp32|fp16|q8_0>.bin         word prediction head (decoder tied to word_embeddings)
#   <model>/gguf/ggml-segment_head-<fp32|fp16|q8_0>.bin    segmentation query / key / box MLPs
#   <model>/gguf/word_keys.json                             word of every token for the generation (with lm_head)
# Tensor record: n_dims, name_len, ggml type, dims (reversed: ne[0] first), name, data (as gliclass-instruct-to-ggml.py).
#
# --ftype (file type, as llama.cpp): 0 all f32, 1 matrices f16, 7 matrices q8_0.
# Only the 2-D weights of the linear layers and word_embeddings are converted (mul_mat / get_rows);
# everything else stays f32: biases, norms, conv kernels, and the embedding tables used elementwise
# (rel_embeddings goes through ggml_norm, which takes f32 only).

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="OmniDeBERTa-170M-A60M-Embedder")
parser.add_argument("--ftype", type=int, choices=[0, 1, 7], default=0)
parser.add_argument("--modalities", default=None,
                    help="comma-separated modalities to export, text always (default: all of config.json); "
                         "load the model with the same modalities")
args = parser.parse_args()

MAGIC = 0x67676d6c
FTYPE_NAME = {0: "fp32", 1: "fp16", 7: "q8_0"}

# ggml_type values written per tensor
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
QK8_0 = 32  # values per q8_0 block

KEEP_F32 = ("rel_embeddings", "row_embeddings", "column_embeddings", "modality_embeddings")

out_dir = os.path.join(args.model, "gguf")
os.makedirs(out_dir, exist_ok=True)

with open(os.path.join(args.model, "config.json")) as f:
    hparams = json.load(f)

print(f"Loading {args.model}...")
checkpoint = safe_open(os.path.join(args.model, "model.safetensors"), framework="pt")

# the C++ backbone implements the released configuration only
assert hparams.get("relative_attention", True), "relative_attention=False is not supported"
assert hparams.get("share_att_key", True), "share_att_key=False (separate position projections) is not supported"
assert not hparams.get("position_biased_input", False), "position_biased_input=True is not supported"
assert "layer_norm" in hparams.get("norm_rel_ebd", "none"), "norm_rel_ebd without layer_norm is not supported"

# weights of a modality the model is not built for are skipped, as transformers does when loading
model_modalities = hparams.get("modalities", ["text", "image", "audio"])
modalities = model_modalities if args.modalities is None else ["text"] + [m for m in args.modalities.split(",") if m != "text"]
missing = [m for m in modalities if m not in model_modalities]
assert not missing, f"the model has no {missing} modality (config.json: {model_modalities})"
print(f"Modalities: {modalities}")
SKIP = []
if "image" not in modalities:
    SKIP += ["embeddings.image_stem.", ".image_intermediate.", ".image_output."]
if "audio" not in modalities:
    SKIP += ["embeddings.audio_stem.", ".audio_intermediate.", ".audio_output."]


def quantize_q8_0(data):
    """ggml quantize_row_q8_0_ref: blocks of 32 along ne[0] -> {f16 d = amax / 127, int8 qs[32] = round(x / d)}."""
    blocks = data.astype(np.float32).reshape(-1, QK8_0)
    amax = np.abs(blocks).max(axis=1)
    d = amax / np.float32(127)
    inv_d = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    scaled = blocks * inv_d[:, None]
    qs = np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))  # roundf: half away from zero

    packed = np.empty(blocks.shape[0], dtype=[("d", "<f2"), ("qs", "i1", (QK8_0,))])
    packed["d"] = d.astype(np.float16)
    packed["qs"] = qs.astype(np.int8)
    return packed


def tensor_type(name, data):
    if args.ftype == 0 or data.ndim != 2 or not name.endswith(".weight") or any(keep in name for keep in KEEP_F32):
        return GGML_TYPE_F32
    if args.ftype == 7:
        if data.shape[-1] % QK8_0 == 0:
            return GGML_TYPE_Q8_0
        print(f"  {name}: row of {data.shape[-1]} is not a multiple of {QK8_0}, kept f16")
    return GGML_TYPE_F16


def write_tensor(fout, name, tensor):
    data = tensor.float().numpy()
    if data.ndim == 0:
        data = data.reshape(1)
    n_dims = data.ndim

    l_type = tensor_type(name, data)
    if l_type == GGML_TYPE_Q8_0:
        out = quantize_q8_0(data)
    elif l_type == GGML_TYPE_F16:
        out = data.astype(np.float16)
    else:
        out = data.astype(np.float32)

    encoded_name = name.encode("utf-8")
    fout.write(struct.pack("iii", n_dims, len(encoded_name), l_type))
    for i in range(n_dims):
        fout.write(struct.pack("i", data.shape[n_dims - 1 - i]))
    fout.write(encoded_name)
    out.tofile(fout)
    print(f"  {name}: {list(data.shape)} {'q8_0' if l_type == GGML_TYPE_Q8_0 else out.dtype}")


def export_part(part, prefixes, strip_prefix, write_header):
    fname = os.path.join(out_dir, f"ggml-{part}-{FTYPE_NAME[args.ftype]}.bin")
    tensors = []
    for full_name in checkpoint.keys():
        if not any(full_name.startswith(prefix) for prefix in prefixes):
            continue
        name = full_name[len(strip_prefix):] if full_name.startswith(strip_prefix) else full_name
        if any(skip in name for skip in SKIP):
            print(f"  SKIP {name}")
            continue
        tensors.append((full_name, name))

    # a checkpoint without the head (the embedders): no file, so the builder leaves its stage out
    if not tensors:
        if os.path.exists(fname):
            os.remove(fname)
        print(f"{part}: no tensors, {fname} not written")
        return 0

    with open(fname, "wb") as fout:
        write_header(fout)
        for full_name, name in tensors:
            write_tensor(fout, name, checkpoint.get_tensor(full_name))
    print(f"{part}: {len(tensors)} tensors written to {fname}")
    return len(tensors)


def write_magic(fout):
    fout.write(struct.pack("i", MAGIC))


def write_encoder_header(fout):
    # same layout as the DeBERTa backbone of gliclass-instruct-to-ggml.py (magic + 14 hparams);
    # the OmniDeBERTa-specific settings (stems, experts, 2-D positions) are read from config.json
    fout.write(struct.pack("i", MAGIC))
    fout.write(struct.pack("i", hparams["vocab_size"]))
    fout.write(struct.pack("i", hparams["max_position_embeddings"]))
    fout.write(struct.pack("i", hparams["hidden_size"]))
    fout.write(struct.pack("i", hparams["intermediate_size"]))
    fout.write(struct.pack("i", hparams["num_attention_heads"]))
    fout.write(struct.pack("i", hparams["num_hidden_layers"]))
    fout.write(struct.pack("i", hparams.get("position_buckets", 512)))
    fout.write(struct.pack("i", hparams.get("max_relative_positions", -1)))
    fout.write(struct.pack("i", args.ftype))
    fout.write(struct.pack("i", hparams.get("embedding_size", hparams["hidden_size"])))
    fout.write(struct.pack("i", 0))  # type_vocab_size
    fout.write(struct.pack("i", int(hparams.get("position_biased_input", False))))
    fout.write(struct.pack("f", hparams.get("layer_norm_eps", 1e-7)))

    pos_att_type = hparams.get("pos_att_type", ["c2p"])
    pos_att_flags = 0
    if "c2p" in pos_att_type: pos_att_flags |= 1
    if "p2c" in pos_att_type: pos_att_flags |= 2
    fout.write(struct.pack("i", pos_att_flags))


# backbone: model.embeddings.* / model.encoder.* -> embeddings.* / encoder.*
export_part("encoder_model", ("model.embeddings.", "model.encoder."), "model.", write_encoder_header)

# pooler: model.pooler.* -> pooler.*
export_part("pooler", ("model.pooler.",), "model.", write_magic)

# word prediction head, shared by OmniDebertaForMaskedLM (describe) and OmniDebertaForCTC (transcribe);
# its decoder weight is word_embeddings (tie_word_embeddings)
export_part("lm_head", ("lm_head.",), "", write_magic)

# segmentation heads (segment)
export_part("segment_head", ("segment_query.", "segment_key.", "segment_box.") if "image" in modalities else (), "", write_magic)

# repetition penalty of the mask-predict generation: the word of every token (HF word_keys), one file for every ftype
if any(name.startswith("lm_head.") for name in checkpoint.keys()):
    tokenizer = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    index, word_keys = {}, []
    for token_id in range(hparams["vocab_size"]):
        word = (tokenizer.id_to_token(token_id) or "").lstrip("▁").lower()
        word_keys.append(index.setdefault(word, len(index)) if sum(c.isalnum() for c in word) >= 2 else -1)
    fname = os.path.join(out_dir, "word_keys.json")
    with open(fname, "w") as f:
        json.dump({"vocab_size": hparams["vocab_size"], "word_keys": word_keys}, f, separators=(",", ":"))
    print(f"word_keys: {len(word_keys)} ids written to {fname}")

# report checkpoint tensors that went nowhere
exported_prefixes = ("model.embeddings.", "model.encoder.", "model.pooler.", "lm_head.", "segment_query.", "segment_key.", "segment_box.")
unexported = [name for name in checkpoint.keys() if not name.startswith(exported_prefixes)]
if unexported:
    print(f"not exported: {unexported}")

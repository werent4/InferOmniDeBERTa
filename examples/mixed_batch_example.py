import os
import sys
import wave

import numpy as np
import torch
from PIL import Image

from transformers import AutoModel, AutoProcessor


def load_wav(path):
    # mono 16-bit PCM at 16 kHz
    with wave.open(path, "rb") as f:
        frames = f.readframes(f.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / np.float32(32768.0)


model_id = sys.argv[1] if len(sys.argv) > 1 else "knowledgator/OmniDeBERTa-300M-A115M-Embedder"
assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id, device_map="auto", dtype=torch.float32)

cats = Image.open(os.path.join(assets, "cats.png")).convert("RGB")
speech = load_wav(os.path.join(assets, "speech.wav"))
IMG, AUD = processor.image_token, processor.audio_token


queries = processor(text=["cats on a blanket", "a man giving a speech", "a city council meeting"], return_tensors="pt")
documents = processor(
    text=[
        IMG,
        f"{IMG}Two cats are sleeping.",
        AUD,
        "The council voted to add three new bus lines.",
        f"Look at this{IMG}and listen to this{AUD}",
    ],
    images=[cats, cats, cats],
    audio=[speech, speech],
    return_tensors="pt",
)

with torch.inference_mode():
    query_embeddings = model(**queries.to(model.device)).pooler_output
    document_embeddings = model(**documents.to(model.device)).pooler_output

print(query_embeddings @ document_embeddings.T)  # cosine similarities: the embeddings are normalized

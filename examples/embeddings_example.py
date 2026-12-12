import sys

import numpy as np
import torch
from PIL import Image

from transformers import AutoModel, AutoProcessor


model_id = sys.argv[1] if len(sys.argv) > 1 else "knowledgator/OmniDeBERTa-300M-A115M-Embedder"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id, device_map="auto", dtype=torch.float32)

image = Image.new("RGB", (320, 240), "red")
speech = np.zeros(16000, dtype=np.float32)  # 1 s at 16 kHz

with torch.inference_mode():
    texts = model(**processor(text=["a red square", "silence"], return_tensors="pt").to(model.device)).pooler_output
    images = model(**processor(images=[image], return_tensors="pt").to(model.device)).pooler_output
    clips = model(**processor(audio=[speech], return_tensors="pt").to(model.device)).pooler_output

print(texts @ images.T, "\n", texts @ clips.T)  # cosine similarities: the embeddings are normalized

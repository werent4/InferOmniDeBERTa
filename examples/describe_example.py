import sys

import torch
from PIL import Image

from transformers import AutoModelForMaskedLM, AutoProcessor


model_id = sys.argv[1] if len(sys.argv) > 1 else "knowledgator/OmniDeBERTa-300M-A115M-Base"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForMaskedLM.from_pretrained(model_id, device_map="auto", dtype=torch.float32)

image = Image.new("RGB", (320, 240), "red")
inputs = processor(images=[image], task="describe", return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, tokenizer=processor.tokenizer)
print(processor.batch_decode(output, skip_special_tokens=True))

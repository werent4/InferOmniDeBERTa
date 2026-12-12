import os
import sys
import wave

import numpy as np
import torch

from transformers import AutoModelForMaskedLM, AutoProcessor


def load_wav(path):
    # mono 16-bit PCM at 16 kHz
    with wave.open(path, "rb") as f:
        frames = f.readframes(f.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / np.float32(32768.0)


model_id = sys.argv[1] if len(sys.argv) > 1 else "knowledgator/OmniDeBERTa-300M-A115M-Base"
assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForMaskedLM.from_pretrained(model_id, device_map="auto", dtype=torch.float32)

clips = [load_wav(os.path.join(assets, "speech.wav")), load_wav(os.path.join(assets, "supervisor.wav"))]
inputs = processor(audio=clips, task="transcribe", return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, tokenizer=processor.tokenizer)
print(processor.batch_decode(output, skip_special_tokens=True))

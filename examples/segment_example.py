import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

from transformers import AutoProcessor, OmniDebertaForImageSegmentation


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def nms(boxes, scores, threshold=0.5):
    # every patch predicts the box of its instance: keep one box per instance
    kept = []
    for i in np.argsort(-scores):
        if all(iou(boxes[i], boxes[k]) < threshold for k in kept):
            kept.append(i)
    return boxes[kept]


model_id = sys.argv[1] if len(sys.argv) > 1 else "knowledgator/OmniDeBERTa-300M-A115M-Base"
assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
outputs = os.path.join(assets, "outputs")
os.makedirs(outputs, exist_ok=True)
processor = AutoProcessor.from_pretrained(model_id)
model = OmniDebertaForImageSegmentation.from_pretrained(model_id, device_map="auto", dtype=torch.float32)

image = Image.open(os.path.join(assets, "peace_hands.jpeg")).convert("RGB")
phrases = ["the peace hands", "the peace hand on the left"]
IMG = processor.image_token
inputs = processor(text=[f"{IMG}{phrase}" for phrase in phrases], images=[image] * len(phrases), task="segment",
                   return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model(**inputs)

# the model sees the image resized to image_size x image_size, cut into grid x grid patches
size, patch = model.config.image_size, model.config.patch_size
grid = size // patch
scale = np.array([image.width / size, image.height / size] * 2)
for phrase, logits, boxes in zip(phrases, output.logits.cpu().numpy(), output.pred_boxes.cpu().numpy()):
    mask = logits > 0
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for p in np.flatnonzero(mask):
        y, x = divmod(p, grid)
        draw.rectangle([x * patch * scale[0], y * patch * scale[1], (x + 1) * patch * scale[0], (y + 1) * patch * scale[1]],
                       fill=(255, 0, 0, 90))
    canvas = Image.alpha_composite(image.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(canvas)
    instances = nms(boxes[mask] * scale, logits[mask])
    for box in instances:
        draw.rectangle(box.tolist(), outline=(0, 200, 0, 255), width=2)

    path = os.path.join(outputs, f"peace_hands_{phrase.replace(' ', '_')}.png")
    canvas.convert("RGB").save(path)
    print(f"{phrase!r}: {mask.sum()} / {mask.size} patches, {len(instances)} boxes -> {path}")

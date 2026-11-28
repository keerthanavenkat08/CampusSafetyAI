import torch
from pathlib import Path

MODEL_PATH = Path("models/violence_x3d_m.pt")

print("Loading violence detection model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

print("Model loaded successfully! ✅")

print("\n=== CONFIGURATION ===")

config = checkpoint["config"]

print(config)

print("\n=== MODEL WEIGHT KEYS (first 20) ===")

model_weights = checkpoint["model"]

for i, key in enumerate(model_weights.keys()):

    if i >= 20:
        break

    print(key, "->", model_weights[key].shape)
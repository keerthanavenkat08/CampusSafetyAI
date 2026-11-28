from ultralytics import YOLO
from pathlib import Path

print("Loading pretrained YOLO11n model...")
model = YOLO("src/yolo11n.pt")

print("Starting ID-card detector training...")

results = model.train(
    data=str(Path("data/id_card_single_class/data.yaml").resolve()),
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    patience=15,
    project="runs/id_card_training",
    name="yolo11n_id_card_single_class",
    exist_ok=False,
    plots=True
)

print("Training completed!")
print("Best model location:")
print("runs/id_card_training/yolo11n_id_card_single_class/weights/best.pt")

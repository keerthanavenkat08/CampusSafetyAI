import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorchvideo.models.hub import x3d_m


# Paths
PROJECT = Path(__file__).resolve().parent
DATASET = Path(
    r"C:\Users\keerthana\Downloads\RWF-2000\RWF-2000\val"
)
CHECKPOINT = PROJECT / "models" / "x3d_m_rwf2000_best.pth"
OUTPUT = PROJECT / "results"

NUM_FRAMES = 32
FRAME_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model():
    print("Loading X3D-M model...")

    model = x3d_m(pretrained=False)

    in_features = model.blocks[-1].proj.in_features
    model.blocks[-1].proj = nn.Linear(in_features, 2)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    print("Device:", DEVICE)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Stored validation accuracy:", checkpoint.get("val_accuracy"))

    return model


def read_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    while True:
        success, frame = cap.read()

        if not success:
            break

        frames.append(frame)

    cap.release()

    if not frames:
        return None

    indices = np.linspace(
        0, len(frames) - 1, NUM_FRAMES
    ).astype(np.int64)

    sampled = [frames[i] for i in indices]

    processed = []

    for frame in sampled:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (FRAME_SIZE, FRAME_SIZE))
        rgb = rgb.astype(np.float32) / 255.0
        processed.append(rgb)

    array = np.asarray(processed, dtype=np.float32)

    # T,H,W,C -> C,T,H,W
    array = np.transpose(array, (3, 0, 1, 2))

    # Add batch dimension
    array = np.expand_dims(array, axis=0)

    return torch.from_numpy(array)


def calculate_metrics(tp, tn, fp, fn):
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    print("\n========== EVALUATION RESULTS ==========")
    print("Total evaluated videos:", total)
    print(f"Accuracy:     {accuracy * 100:.2f}%")
    print(f"Precision:    {precision * 100:.2f}%")
    print(f"Recall:       {recall * 100:.2f}%")
    print(f"Specificity:  {specificity * 100:.2f}%")
    print(f"F1-score:     {f1 * 100:.2f}%")

    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("              NonFight  Fight")
    print(f"Actual NonFight   {tn:4d}    {fp:4d}")
    print(f"Actual Fight      {fn:4d}    {tp:4d}")


def main():
    OUTPUT.mkdir(exist_ok=True)

    model = load_model()

    tp = tn = fp = fn = 0
    skipped = 0
    records = []

    classes = [
        ("NonFight", 0),
        ("Fight", 1)
    ]

    for folder, actual in classes:
        video_files = sorted((DATASET / folder).glob("*.avi"))

        print(f"\nEvaluating {folder}: {len(video_files)} videos")

        for index, video_path in enumerate(video_files, start=1):

            tensor = read_video(video_path)

            if tensor is None:
                print("Skipped unreadable video:", video_path.name)
                skipped += 1
                continue

            tensor = tensor.to(DEVICE)

            with torch.no_grad():
                outputs = model(tensor)
                probabilities = torch.softmax(outputs, dim=1)

            predicted = int(torch.argmax(probabilities, dim=1).item())
            fight_probability = float(probabilities[0, 1].item())

            if actual == 1 and predicted == 1:
                tp += 1
            elif actual == 0 and predicted == 0:
                tn += 1
            elif actual == 0 and predicted == 1:
                fp += 1
            else:
                fn += 1

            records.append([
                folder,
                video_path.name,
                "Fight" if predicted == 1 else "NonFight",
                round(fight_probability * 100, 2)
            ])

            if index % 25 == 0:
                print(f"Processed {index}/{len(video_files)}")

    print("\nSkipped videos:", skipped)

    calculate_metrics(tp, tn, fp, fn)

    csv_path = OUTPUT / "x3d_validation_predictions.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Actual Class",
            "Video",
            "Predicted Class",
            "Fight Probability (%)"
        ])

        writer.writerows(records)

    print("\nPredictions saved to:", csv_path)


if __name__ == "__main__":
    main()
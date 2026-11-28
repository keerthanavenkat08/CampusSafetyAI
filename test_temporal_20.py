import cv2
import torch
import numpy as np
from pathlib import Path

from src.violence_detection import ViolenceDetector

NUM_FRAMES = 32
STEP = 8


def load_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()

    if not frames:
        raise RuntimeError(f"Could not read: {path}")

    return frames


def sample_uniform(frames, n):
    if len(frames) >= n:
        idx = torch.linspace(0, len(frames) - 1, n).long()
        return [frames[int(i)] for i in idx]

    result = frames.copy()
    while len(result) < n:
        result.append(result[-1])
    return result


def preprocess(frames, size=224):
    processed = []

    for frame in frames:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (size, size))
        frame = frame.astype(np.float32) / 255.0
        processed.append(frame)

    x = np.array(processed, dtype=np.float32)
    x = np.transpose(x, (3, 0, 1, 2))
    x = np.expand_dims(x, 0)

    return torch.from_numpy(x)


def temporal_probability(detector, path):
    frames = load_video(path)

    if len(frames) < NUM_FRAMES:
        starts = [0]
    else:
        starts = range(
            0,
            len(frames) - NUM_FRAMES + 1,
            STEP
        )

    probabilities = []

    for start in starts:

        segment = frames[start:start + NUM_FRAMES]

        tensor = preprocess(
            segment,
            detector.frame_size
        )

        label, confidence = detector.predict(
            tensor
        )

        fight_probability = (
            confidence
            if label == "Fight"
            else 1.0 - confidence
        )

        probabilities.append(
            fight_probability
        )

    return max(probabilities)

def main():
    detector = ViolenceDetector()

    root = Path("data/RWF-2000/RWF-2000/val")

    fight_videos = sorted((root / "Fight").glob("*.avi"))[:10]
    nonfight_videos = sorted((root / "NonFight").glob("*.avi"))[:10]

    results = []

    print("\n" + "=" * 70)
    print("TEMPORAL X3D TEST — 10 FIGHT + 10 NONFIGHT")
    print("=" * 70)

    for label, videos in [
        ("Fight", fight_videos),
        ("NonFight", nonfight_videos)
    ]:
        for i, video in enumerate(videos, 1):
            prob = temporal_probability(detector, video)
            prediction = "Fight" if prob >= 0.60 else "NonFight"

            results.append((label, prediction, prob))

            print(
                f"{label:8s} | {i:02d}/10 | "
                f"Prediction: {prediction:8s} | "
                f"Fight probability: {prob * 100:.2f}%"
            )

    correct = sum(actual == pred for actual, pred, _ in results)

    fight_total = sum(actual == "Fight" for actual, _, _ in results)
    nonfight_total = sum(actual == "NonFight" for actual, _, _ in results)

    fight_correct = sum(
        actual == "Fight" and pred == "Fight"
        for actual, pred, _ in results
    )

    nonfight_correct = sum(
        actual == "NonFight" and pred == "NonFight"
        for actual, pred, _ in results
    )

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(f"Overall accuracy : {correct}/20 = {correct/20*100:.2f}%")
    print(f"Fight detection  : {fight_correct}/10 = {fight_correct/10*100:.2f}%")
    print(f"NonFight correct : {nonfight_correct}/10 = {nonfight_correct/10*100:.2f}%")

    print("\nNote: this is a small 20-video temporal check,")
    print("not the official full-dataset evaluation.")


if __name__ == "__main__":
    main()

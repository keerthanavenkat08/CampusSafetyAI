import cv2
import torch
from collections import deque

from src.violence_detection import ViolenceDetector
from violence_alert import create_violence_alert


VIDEO_PATH = "data/RWF-2000/RWF-2000/val/Fight/YDOJvzChqSg_3.avi"

WINDOW_SIZE = 32
STEP = 8

FIGHT_THRESHOLD = 0.60
REQUIRED_FIGHT_WINDOWS = 2


def preprocess_frames(frames, frame_size):
    import numpy as np

    processed = []

    for frame in frames:
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (frame_size, frame_size)
        )

        frame = frame.astype("float32") / 255.0
        processed.append(frame)

    arr = np.array(
        processed,
        dtype=np.float32
    )

    arr = np.transpose(
        arr,
        (3, 0, 1, 2)
    )

    arr = np.expand_dims(
        arr,
        axis=0
    )

    return torch.from_numpy(arr)


def main():

    print("\n" + "=" * 60)
    print("CampusSafetyAI - Realtime Violence Detection")
    print("=" * 60)

    detector = ViolenceDetector()

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    buffer = deque(maxlen=WINDOW_SIZE)

    frame_count = 0
    fight_windows = 0
    alert_created = False

    print("\nProcessing video...")
    print("Fight threshold:", FIGHT_THRESHOLD)
    print("Required Fight windows:", REQUIRED_FIGHT_WINDOWS)

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_count += 1
        buffer.append(frame)

        if len(buffer) < WINDOW_SIZE:
            continue

        if (frame_count - WINDOW_SIZE) % STEP != 0:
            continue

        frames = list(buffer)

        tensor = preprocess_frames(
            frames,
            detector.frame_size
        )

        label, confidence = detector.predict(
            tensor
        )

        if label == "Fight":
            fight_probability = confidence
        else:
            fight_probability = 1.0 - confidence

        if fight_probability >= FIGHT_THRESHOLD:
            fight_windows += 1
        else:
            fight_windows = 0

        print(
            f"Frame {frame_count:04d} | "
            f"{label:8s} | "
            f"Fight probability: "
            f"{fight_probability * 100:.2f}% | "
            f"Consecutive Fight windows: "
            f"{fight_windows}"
        )

        if (
            fight_windows >= REQUIRED_FIGHT_WINDOWS
            and not alert_created
        ):

            print("\n🚨 SUSTAINED VIOLENCE DETECTED!")

            create_violence_alert(
                fight_probability * 100
            )

            alert_created = True

    cap.release()

    print("\n" + "=" * 60)
    print("Detection completed")
    print("=" * 60)

    if alert_created:
        print("🚨 Violence alert was created.")
    else:
        print("✅ No sustained violence detected.")


if __name__ == "__main__":
    main()

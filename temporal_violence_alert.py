import cv2
import torch
import numpy as np

from src.violence_detection import ViolenceDetector


VIDEO_PATH = "/home/keerthana/CampusSafetyAI/data/RWF-2000/RWF-2000/val/Fight/YDOJvzChqSg_3.avi"

NUM_FRAMES = 32
NUM_WINDOWS = 5

SMOOTHING_WINDOW = 3
FIGHT_THRESHOLD = 0.50
ALERT_THRESHOLD = 0.60


def load_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames = []

    while True:
        success, frame = cap.read()

        if not success:
            break

        frames.append(frame)

    cap.release()

    if not frames:
        raise RuntimeError("No frames found in video.")

    return frames


def sample_uniform(frames, num_frames):
    if len(frames) == 0:
        raise RuntimeError("Empty frame segment.")

    if len(frames) >= num_frames:
        indices = torch.linspace(
            0,
            len(frames) - 1,
            num_frames
        ).long()

        return [frames[int(i)] for i in indices]

    sampled = frames.copy()

    while len(sampled) < num_frames:
        sampled.append(sampled[-1])

    return sampled


def preprocess_frames(frames, frame_size):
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

        frame = frame.astype(
            np.float32
        ) / 255.0

        processed.append(frame)

    frames = np.array(
        processed,
        dtype=np.float32
    )

    # T,H,W,C -> C,T,H,W
    frames = np.transpose(
        frames,
        (3, 0, 1, 2)
    )

    # C,T,H,W -> 1,C,T,H,W
    frames = np.expand_dims(
        frames,
        axis=0
    )

    return torch.from_numpy(frames)


def predict_window(detector, frames):
    sampled = sample_uniform(
        frames,
        NUM_FRAMES
    )

    tensor = preprocess_frames(
        sampled,
        detector.frame_size
    )

    label, confidence = detector.predict(
        tensor
    )

    if label == "Fight":
        fight_probability = confidence
    else:
        fight_probability = 1.0 - confidence

    return label, fight_probability


def main():

    print("\n" + "=" * 60)
    print("CampusSafetyAI - Temporal Violence Smoothing")
    print("=" * 60)

    detector = ViolenceDetector()

    print("\nLoading video...")

    frames = load_video(
        VIDEO_PATH
    )

    total_frames = len(frames)

    print(
        f"Total frames: {total_frames}"
    )

    # Create several overlapping temporal windows
    max_start = max(
        0,
        total_frames - NUM_FRAMES
    )

    starts = np.linspace(
        0,
        max_start,
        NUM_WINDOWS
    ).astype(int)

    probabilities = []

    print("\n" + "-" * 60)
    print("WINDOW PREDICTIONS")
    print("-" * 60)

    for index, start in enumerate(starts):

        end = min(
            start + NUM_FRAMES,
            total_frames
        )

        segment = frames[start:end]

        label, fight_probability = predict_window(
            detector,
            segment
        )

        probabilities.append(
            fight_probability
        )

        print(
            f"Window {index + 1:02d} "
            f"| Frames {start + 1}-{end} "
            f"| {label:8s} "
            f"| Fight probability: "
            f"{fight_probability * 100:.2f}%"
        )

    print("\n" + "-" * 60)
    print("TEMPORAL SMOOTHING")
    print("-" * 60)

    smoothed_values = []

    for i in range(
        len(probabilities)
    ):

        start = max(
            0,
            i - SMOOTHING_WINDOW + 1
        )

        values = probabilities[start:i + 1]

        average_probability = (
            sum(values) / len(values)
        )

        smoothed_values.append(
            average_probability
        )

        print(
            f"Window {i + 1:02d} "
            f"| Smoothed Fight probability: "
            f"{average_probability * 100:.2f}%"
        )

    final_probability = max(
        smoothed_values
    )

    print("\n" + "=" * 60)
    print("FINAL DECISION")
    print("=" * 60)

    print(
        f"\nMaximum smoothed Fight probability: "
        f"{final_probability * 100:.2f}%"
    )

    if final_probability >= ALERT_THRESHOLD:

        print(
            "\n🚨 POSSIBLE VIOLENCE DETECTED"
        )

    elif final_probability >= FIGHT_THRESHOLD:

        print(
            "\n⚠️ SUSPICIOUS / BORDERLINE INTERACTION"
        )

    else:

        print(
            "\n✅ NO VIOLENCE DETECTED"
        )


if __name__ == "__main__":
    main()
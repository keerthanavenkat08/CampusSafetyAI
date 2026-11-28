import cv2
import torch
import numpy as np

from src.violence_detection import ViolenceDetector


VIDEO_PATH = "/home/keerthana/data/RWF-2000/val/Fight/YDOJvzChqSg_3.avi"


def preprocess_video(cap, num_frames, frame_size):

    all_frames = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (frame_size, frame_size)
        )

        all_frames.append(frame)

    if len(all_frames) == 0:
        raise RuntimeError("Could not read video.")

    # Same sampling method used during training
    if len(all_frames) >= num_frames:

        indices = torch.linspace(
            0,
            len(all_frames) - 1,
            num_frames
        ).long()

        frames = [
            all_frames[i]
            for i in indices
        ]

    else:

        frames = all_frames.copy()

        while len(frames) < num_frames:
            frames.append(frames[-1])

    frames = np.array(
        frames,
        dtype=np.float32
    )

    # Normalize exactly like training
    frames = frames / 255.0

    # T,H,W,C -> C,T,H,W
    frames = np.transpose(
        frames,
        (3, 0, 1, 2)
    )

    # Add batch dimension
    frames = np.expand_dims(
        frames,
        axis=0
    )

    return torch.tensor(
        frames,
        dtype=torch.float32
    )


def main():

    print("\n" + "=" * 60)
    print("X3D-M FIGHT VIDEO TEST")
    print("=" * 60)

    print("\nLoading model...")

    detector = ViolenceDetector()

    cap = cv2.VideoCapture(
        VIDEO_PATH
    )

    if not cap.isOpened():

        print(
            "ERROR: Could not open video:"
        )
        print(VIDEO_PATH)
        return

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print(
        "\nActual video:"
    )
    print(VIDEO_PATH)

    print(
        "Total frames:",
        total_frames
    )

    print(
        "\nSelecting 32 frames uniformly..."
    )

    input_tensor = preprocess_video(
        cap,
        detector.num_frames,
        detector.frame_size
    )

    cap.release()

    print(
        "Input shape:",
        input_tensor.shape
    )

    input_tensor = input_tensor.to(
        detector.device
    )

    print("\nRunning X3D-M prediction...")

    label, confidence = detector.predict(
        input_tensor
    )

    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)

    print(
        "Actual class: Fight"
    )

    print(
        "Predicted class:",
        label
    )

    print(
        f"Confidence: "
        f"{confidence * 100:.2f}%"
    )

    if label == "Fight":

        print(
            "\n✅ Correct prediction!"
        )

    else:

        print(
            "\n❌ Model predicted NonFight."
        )


if __name__ == "__main__":
    main()
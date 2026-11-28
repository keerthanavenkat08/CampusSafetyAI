import cv2
import torch
import numpy as np

from test_load_violence import ViolenceDetector
from violence_alert import create_violence_alert


# -----------------------------
# VIDEO LOADING + PREPROCESSING
# Same preprocessing as training
# -----------------------------
def load_video(video_path, num_frames=32, frame_size=224):

    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        # BGR → RGB
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Resize
        frame = cv2.resize(
            frame,
            (frame_size, frame_size)
        )

        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise RuntimeError(
            "Could not read video"
        )

    # Uniformly sample frames
    if len(frames) >= num_frames:

        indices = torch.linspace(
            0,
            len(frames) - 1,
            num_frames
        ).long()

        frames = [
            frames[i]
            for i in indices
        ]

    else:

        while len(frames) < num_frames:
            frames.append(frames[-1])

    # Convert to NumPy
    frames = np.array(frames)

    # Normalize
    frames = frames.astype(
        np.float32
    ) / 255.0

    # T, H, W, C → C, T, H, W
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


# -----------------------------
# MAIN
# -----------------------------
def main():

    import sys

    if len(sys.argv) < 2:
        print("Usage: python test_video_violence.py <video_path>")
        return

    video_path = sys.argv[1]

    print("Testing video:", video_path)

    print("\nLoading violence detection model...")

    detector = ViolenceDetector()

    print("Loading video... 🎥")

    try:

        input_tensor = load_video(
            video_path,
            detector.num_frames,
            detector.frame_size
        )

    except Exception as error:

        print("❌ Error loading video:", error)
        return

    input_tensor = input_tensor.to(
        detector.device
    )

    print(
        "Input shape:",
        input_tensor.shape
    )

    print("\nRunning violence prediction...")

    with torch.no_grad():

        output = detector.model(
            input_tensor
        )

    probabilities = torch.softmax(
        output,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = (
        probabilities[0][predicted_class]
        .item()
        * 100
    )

    # Training labels
    # 0 = NonFight
    # 1 = Fight
    class_names = [
        "NonFight",
        "Fight"
    ]

    print("\n-----------------------------")
    print("PREDICTION RESULT")
    print("-----------------------------")

    print(
        "Prediction:",
        class_names[predicted_class]
    )

    print(
        "Confidence:",
        f"{confidence:.2f}%"
    )

    # -----------------------------
    # AUTOMATIC ALERT
    # -----------------------------
    if predicted_class == 1:

        print(
            "\n🚨 VIOLENCE DETECTED!"
        )

        create_violence_alert(
            confidence
        )

    else:

        print(
            "\n✅ No violence detected."
        )

        print(
            "No alert created."
        )

    print(
        "\n🎉 Detection completed successfully!"
    )


if __name__ == "__main__":
    main()
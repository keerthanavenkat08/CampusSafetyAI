import time
from pathlib import Path

import cv2
from ultralytics import YOLO


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "src" / "yolo11n.pt"
OUTPUT_PATH = PROJECT_ROOT / "results" / "live_detection_output.mp4"


def main():

    # Check if YOLO model exists
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

    # Create results folder if it doesn't exist
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Load YOLO model
    model = YOLO(str(MODEL_PATH))

    # Open live webcam
    cap = cv2.VideoCapture(0)

    # Check webcam
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    # Get webcam properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Save live detection video
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    print("Live webcam detection started.")
    print("Press 'q' to stop.")

    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # YOLO detection and tracking
        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=0.5,
            verbose=False,
        )

        # Draw detection and tracking boxes
        annotated_frame = results[0].plot()

        # Show webcam output
        cv2.imshow("CampusSafetyAI - Live Detection", annotated_frame)

        # Save output video
        writer.write(annotated_frame)

        # Press Q to stop
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release everything
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"Live detection stopped. Video saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
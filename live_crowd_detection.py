from pathlib import Path
from datetime import datetime
import time

import cv2
from ultralytics import YOLO


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "src" / "yolo11n.pt"

ALERTS_FOLDER = PROJECT_ROOT / "alerts"
RESULTS_FOLDER = PROJECT_ROOT / "results"

OUTPUT_PATH = RESULTS_FOLDER / "live_crowd_detection_output.mp4"


# Crowd thresholds
MODERATE_CROWD_THRESHOLD = 5
HIGH_CROWD_THRESHOLD = 10


def main():

    # Check model
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    # Create folders
    ALERTS_FOLDER.mkdir(parents=True, exist_ok=True)
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    # Load YOLO model
    model = YOLO(str(MODEL_PATH))

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    # Get webcam dimensions
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    # Video writer
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # Alert control
    crowd_alert_active = False
    last_alert_time = 0
    alert_cooldown = 5

    print("Live crowd detection started.")
    print("Press Q to stop.")

    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Detect and track people
        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=0.5,
            verbose=False
        )

        # Draw detections
        annotated_frame = results[0].plot()

        # Count people
        person_count = 0

        if results[0].boxes is not None:
            person_count = len(results[0].boxes)

        # Determine crowd status
        if person_count >= HIGH_CROWD_THRESHOLD:

            crowd_status = "HIGH CROWD"
            crowd_alert = True

        elif person_count >= MODERATE_CROWD_THRESHOLD:

            crowd_status = "MODERATE CROWD"
            crowd_alert = True

        else:

            crowd_status = "NORMAL"
            crowd_alert = False

        # Display people count
        cv2.putText(
            annotated_frame,
            f"People Count: {person_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        # Display crowd status
        cv2.putText(
            annotated_frame,
            f"Crowd Status: {crowd_status}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0) if not crowd_alert else (0, 0, 255),
            2
        )

        # Save crowd alert
        if crowd_alert:

            current_time = time.time()

            if (
                not crowd_alert_active
                or current_time - last_alert_time > alert_cooldown
            ):

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                alert_path = (
                    ALERTS_FOLDER
                    / f"crowd_alert_{timestamp}.jpg"
                )

                cv2.imwrite(
                    str(alert_path),
                    annotated_frame
                )

                print(f"CROWD ALERT SAVED: {alert_path}")

                last_alert_time = current_time

            crowd_alert_active = True

        else:
            crowd_alert_active = False

        # Save video frame
        writer.write(annotated_frame)

        # Show live feed
        cv2.imshow(
            "CampusSafetyAI - Live Crowd Detection",
            annotated_frame
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release everything
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print("Live crowd detection stopped.")
    print(f"Video saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
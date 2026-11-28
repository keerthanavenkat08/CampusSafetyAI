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

OUTPUT_PATH = RESULTS_FOLDER / "live_restricted_area_output.mp4"


def select_restricted_area(frame):

    print("Select the restricted area using the mouse.")
    print("Press ENTER or SPACE to confirm.")
    print("Press C to cancel.")

    roi = cv2.selectROI(
        "Select Restricted Area",
        frame,
        fromCenter=False,
        showCrosshair=True
    )

    cv2.destroyWindow("Select Restricted Area")

    return roi


def main():

    # Check model
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    # Create folders if they do not exist
    ALERTS_FOLDER.mkdir(parents=True, exist_ok=True)
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    # Load YOLO model
    model = YOLO(str(MODEL_PATH))

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    # Read first frame
    success, frame = cap.read()

    if not success:
        raise RuntimeError("Could not read webcam frame")

    # Select restricted area
    x, y, w, h = select_restricted_area(frame)

    # Check if area was selected
    if w == 0 or h == 0:
        print("No restricted area selected.")
        cap.release()
        return

    print(
        f"Restricted area selected: "
        f"x={x}, y={y}, width={w}, height={h}"
    )

    # Get webcam dimensions
    height, width = frame.shape[:2]

    # Video writer
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # Alert control
    intrusion_active = False
    last_alert_time = 0
    alert_cooldown = 5

    print("Live restricted-area detection started.")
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

        # Draw YOLO detections
        annotated_frame = results[0].plot()

        # Draw restricted area
        cv2.rectangle(
            annotated_frame,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            3
        )

        intrusion_detected = False

        # Check detected people
        if results[0].boxes is not None:

            for box in results[0].boxes:

                # Bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Person center point
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                # Check if person enters restricted area
                if (
                    x <= center_x <= x + w
                    and y <= center_y <= y + h
                ):

                    intrusion_detected = True

                    # Mark person's center
                    cv2.circle(
                        annotated_frame,
                        (center_x, center_y),
                        8,
                        (0, 0, 255),
                        -1
                    )

        # If intrusion is detected
        if intrusion_detected:

            cv2.putText(
                annotated_frame,
                "RESTRICTED AREA INTRUSION!",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            current_time = time.time()

            # Save alert image only when new intrusion occurs
            if (
                not intrusion_active
                or current_time - last_alert_time > alert_cooldown
            ):

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                alert_path = (
                    ALERTS_FOLDER
                    / f"restricted_person_{timestamp}.jpg"
                )

                cv2.imwrite(
                    str(alert_path),
                    annotated_frame
                )

                print(
                    f"ALERT SAVED: {alert_path}"
                )

                last_alert_time = current_time

            intrusion_active = True

        else:

            intrusion_active = False

            cv2.putText(
                annotated_frame,
                "RESTRICTED AREA: CLEAR",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        # Save frame to output video
        writer.write(annotated_frame)

        # Show live webcam
        cv2.imshow(
            "CampusSafetyAI - Live Restricted Area Detection",
            annotated_frame
        )

        # Press Q to stop
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release everything
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print("Live detection stopped.")
    print(f"Video saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
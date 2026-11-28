import cv2
from pathlib import Path
from ultralytics import YOLO

from explainable_ai import (
    create_explanation,
    print_explanation,
)

from alert_engine import create_incident


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

VIDEO_PATH = (
    PROJECT_ROOT
    / "data"
    / "videos"
    / "campus.mp4"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "src"
    / "yolo11n.pt"
)


# ============================================================
# SETTINGS
# ============================================================

PERSON_CLASS_ID = 0
CONFIDENCE = 0.25

# Same temporary restricted area used earlier
X1_RATIO = 0.35
Y1_RATIO = 0.25
X2_RATIO = 0.65
Y2_RATIO = 0.85


def main():

    print("\n" + "=" * 70)
    print("REAL RESTRICTED AREA → EXPLAINABLE AI → ALERT TEST")
    print("=" * 70)

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{VIDEO_PATH}"
        )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    rx1 = int(width * X1_RATIO)
    ry1 = int(height * Y1_RATIO)
    rx2 = int(width * X2_RATIO)
    ry2 = int(height * Y2_RATIO)

    frame_number = 0
    incident_created = False

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            conf=CONFIDENCE,
            verbose=False,
        )

        result = results[0]

        if result.boxes.id is None:
            continue

        boxes = (
            result.boxes.xyxy
            .int()
            .cpu()
            .tolist()
        )

        track_ids = (
            result.boxes.id
            .int()
            .cpu()
            .tolist()
        )

        restricted_ids = []

        for box, track_id in zip(
            boxes,
            track_ids
        ):

            x1, y1, x2, y2 = box

            center_x = (x1 + x2) // 2
            center_y = y2

            inside = (
                rx1 <= center_x <= rx2
                and
                ry1 <= center_y <= ry2
            )

            if inside:
                restricted_ids.append(
                    int(track_id)
                )

        # ----------------------------------------------------
        # REAL RESTRICTED-AREA EVENT
        # ----------------------------------------------------

        if restricted_ids and not incident_created:

            print("\nREAL RESTRICTED-AREA EVENT")
            print("-----------------------------")
            print("Frame:", frame_number)
            print(
                "Anonymous track IDs:",
                restricted_ids
            )

            explanation = create_explanation(
                event_type="RESTRICTED_AREA",
                confidence=100.0,
                camera_id="TEST-CAM-01",
                location="Campus Test Video",
                evidence_path=str(VIDEO_PATH),
                track_ids=restricted_ids,
                extra_details={
                    "model": "YOLO11n + ByteTrack",
                    "frame_number": frame_number,
                    "restricted_area": [
                        rx1,
                        ry1,
                        rx2,
                        ry2,
                    ],
                },
            )

            print_explanation(
                explanation
            )

            create_incident(
                explanation=explanation,
                severity="HIGH",
            )

            incident_created = True

            break

    cap.release()

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)

    if incident_created:
        print(
            "✅ Restricted-area incident created."
        )
    else:
        print(
            "No restricted-area event found."
        )


if __name__ == "__main__":
    main()
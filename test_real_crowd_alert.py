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

CROWD_THRESHOLD = 5


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("REAL CROWD → EXPLAINABLE AI → ALERT TEST")
    print("=" * 70)

    model = YOLO(
        str(MODEL_PATH)
    )

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{VIDEO_PATH}"
        )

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

        if result.boxes.id is not None:
            people_count = len(
                result.boxes.id
            )

            track_ids = (
                result.boxes.id
                .int()
                .cpu()
                .tolist()
            )

        else:
            people_count = 0
            track_ids = []

        # ----------------------------------------------------
        # CROWD EVENT
        # ----------------------------------------------------

        if (
            people_count > CROWD_THRESHOLD
            and not incident_created
        ):

            print("\nREAL CROWD EVENT")
            print("-----------------------------")
            print(
                "Frame:",
                frame_number
            )
            print(
                "People count:",
                people_count
            )
            print(
                "Track IDs:",
                track_ids
            )

            explanation = create_explanation(
                event_type="CROWD_ANOMALY",
                confidence=100.0,
                camera_id="TEST-CAM-01",
                location="Campus Test Video",
                evidence_path=str(
                    VIDEO_PATH
                ),
                track_ids=track_ids,
                extra_details={
                    "model": "YOLO11n + ByteTrack",
                    "frame_number": frame_number,
                    "people_count": people_count,
                    "configured_threshold": CROWD_THRESHOLD,
                    "rule": (
                        "People count exceeded "
                        "the configured crowd threshold."
                    ),
                },
            )

            print_explanation(
                explanation
            )

            create_incident(
                explanation=explanation,
                severity="MEDIUM",
            )

            incident_created = True

            break

    cap.release()

    print("\n" + "=" * 70)
    print("CROWD TEST COMPLETE")
    print("=" * 70)

    if incident_created:
        print(
            "✅ Crowd incident created."
        )
    else:
        print(
            "No crowd event found."
        )


if __name__ == "__main__":
    main()
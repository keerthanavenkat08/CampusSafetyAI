import cv2
from pathlib import Path
from ultralytics import YOLO


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# MODEL PATHS
# ============================================================

PERSON_MODEL_PATH = (
    PROJECT_ROOT
    / "src"
    / "yolo11n.pt"
)

FIRE_SMOKE_MODEL_PATH = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "runs"
    / "detect"
    / "results"
    / "smoke_fire"
    / "yolo11n_smoke_fire-2"
    / "weights"
    / "best.pt"
)


# ============================================================
# INPUT / OUTPUT
# ============================================================

VIDEO_PATH = (
    PROJECT_ROOT
    / "data"
    / "videos"
    / "campus.mp4"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "main_pipeline_test.mp4"
)

ALERT_PATH = (
    PROJECT_ROOT
    / "alerts"
)


# ============================================================
# DETECTION SETTINGS
# ============================================================

PERSON_CLASS_ID = 0

PERSON_CONFIDENCE = 0.25

FIRE_SMOKE_CONFIDENCE = 0.25


# ============================================================
# FIRE / SMOKE TEMPORAL CONFIRMATION
# ============================================================

# Detection must continue for this many consecutive
# frames before being considered confirmed.

FIRE_SMOKE_CONFIRM_FRAMES = 3


# ============================================================
# RESTRICTED AREA
#
# Temporary rectangle for demonstration.
#
# Later we will replace this with a user-selected
# polygon through the dashboard.
# ============================================================

RESTRICTED_X1_RATIO = 0.35
RESTRICTED_Y1_RATIO = 0.25

RESTRICTED_X2_RATIO = 0.65
RESTRICTED_Y2_RATIO = 0.85


# ============================================================
# SAVE CONFIRMED FIRE/SMOKE EVIDENCE
# ============================================================

def save_fire_smoke_evidence(
    frame,
    frame_number,
    event_type,
):
    ALERT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"{event_type}_confirmed_"
        f"frame_{frame_number}.jpg"
    )

    filepath = ALERT_PATH / filename

    cv2.imwrite(
        str(filepath),
        frame
    )

    print(
        f"Evidence saved: {filepath}"
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("CampusSafetyAI - Integrated Safety Pipeline")
    print("=" * 70)

    # ========================================================
    # CHECK FILES
    # ========================================================

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"\nInput video not found:\n{VIDEO_PATH}"
        )

    if not PERSON_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"\nPerson model not found:\n"
            f"{PERSON_MODEL_PATH}"
        )

    if not FIRE_SMOKE_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"\nFire/Smoke model not found:\n"
            f"{FIRE_SMOKE_MODEL_PATH}"
        )

    # ========================================================
    # CREATE ALERT FOLDER
    # ========================================================

    ALERT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # LOAD PERSON MODEL
    # ========================================================

    print("\nLoading YOLO11n person model...")

    person_model = YOLO(
        str(PERSON_MODEL_PATH)
    )

    print("YOLO11n person model loaded")

    # ========================================================
    # LOAD FIRE/SMOKE MODEL
    # ========================================================

    print("\nLoading custom Fire/Smoke model...")

    fire_smoke_model = YOLO(
        str(FIRE_SMOKE_MODEL_PATH)
    )

    print("Fire/Smoke model loaded")

    print(
        "Fire/Smoke classes:",
        fire_smoke_model.names
    )

    # ========================================================
    # OPEN VIDEO
    # ========================================================

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{VIDEO_PATH}"
        )

    # ========================================================
    # VIDEO INFORMATION
    # ========================================================

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = (
        cap.get(cv2.CAP_PROP_FPS)
        or 30.0
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print("\nVideo information")
    print("-" * 30)

    print(
        "Video:",
        VIDEO_PATH
    )

    print(
        "Resolution:",
        width,
        "x",
        height
    )

    print(
        "FPS:",
        fps
    )

    print(
        "Total frames:",
        total_frames
    )

    # ========================================================
    # RESTRICTED AREA
    # ========================================================

    rx1 = int(
        width * RESTRICTED_X1_RATIO
    )

    ry1 = int(
        height * RESTRICTED_Y1_RATIO
    )

    rx2 = int(
        width * RESTRICTED_X2_RATIO
    )

    ry2 = int(
        height * RESTRICTED_Y2_RATIO
    )

    print("\nTemporary restricted area:")
    print(
        f"({rx1}, {ry1}) -> "
        f"({rx2}, {ry2})"
    )

    # ========================================================
    # OUTPUT VIDEO
    # ========================================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            f"Could not create output video:\n"
            f"{OUTPUT_PATH}"
        )

    # ========================================================
    # STATISTICS
    # ========================================================

    frame_count = 0

    max_people = 0

    restricted_frames = 0

    # Raw detection counts
    fire_raw_detections = 0
    smoke_raw_detections = 0

    # Confirmed event counts
    fire_confirmed_events = 0
    smoke_confirmed_events = 0

    # Consecutive detection counters
    fire_streak = 0
    smoke_streak = 0

    # Prevent duplicate event alerts while
    # the same event continues
    fire_event_active = False
    smoke_event_active = False

    print("\nProcessing video...\n")

    # ========================================================
    # VIDEO LOOP
    # ========================================================

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_count += 1

            annotated = frame.copy()

            # ==================================================
            # 1. PERSON DETECTION + BYTE TRACK
            # ==================================================

            person_results = person_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[PERSON_CLASS_ID],
                conf=PERSON_CONFIDENCE,
                verbose=False
            )

            person_result = person_results[0]

            people_count = 0
            people_in_area = 0

            # ==================================================
            # DRAW RESTRICTED AREA
            # ==================================================

            cv2.rectangle(
                annotated,
                (rx1, ry1),
                (rx2, ry2),
                (0, 0, 255),
                3
            )

            cv2.putText(
                annotated,
                "RESTRICTED AREA",
                (rx1, max(30, ry1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            # ==================================================
            # PROCESS TRACKED PERSONS
            # ==================================================

            if person_result.boxes.id is not None:

                boxes = (
                    person_result
                    .boxes
                    .xyxy
                    .int()
                    .cpu()
                    .tolist()
                )

                track_ids = (
                    person_result
                    .boxes
                    .id
                    .int()
                    .cpu()
                    .tolist()
                )

                people_count = len(
                    track_ids
                )

                max_people = max(
                    max_people,
                    people_count
                )

                for box, track_id in zip(
                    boxes,
                    track_ids
                ):

                    x1, y1, x2, y2 = box

                    # ------------------------------------------
                    # Bottom-center point
                    # ------------------------------------------

                    center_x = (
                        x1 + x2
                    ) // 2

                    center_y = y2

                    # ------------------------------------------
                    # Restricted area check
                    # ------------------------------------------

                    inside_area = (
                        rx1 <= center_x <= rx2
                        and
                        ry1 <= center_y <= ry2
                    )

                    if inside_area:

                        people_in_area += 1

                        box_color = (
                            0,
                            0,
                            255
                        )

                        label = (
                            f"Person {track_id} "
                            f"RESTRICTED"
                        )

                    else:

                        box_color = (
                            0,
                            255,
                            0
                        )

                        label = (
                            f"Person {track_id}"
                        )

                    # ------------------------------------------
                    # Bounding box
                    # ------------------------------------------

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        box_color,
                        2
                    )

                    # ------------------------------------------
                    # Person label
                    # ------------------------------------------

                    cv2.putText(
                        annotated,
                        label,
                        (
                            x1,
                            max(y1 - 10, 20)
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        box_color,
                        2,
                        cv2.LINE_AA
                    )

                    # ------------------------------------------
                    # Bottom-center point
                    # ------------------------------------------

                    cv2.circle(
                        annotated,
                        (center_x, center_y),
                        5,
                        box_color,
                        -1
                    )

            # ==================================================
            # RESTRICTED AREA STATUS
            # ==================================================

            if people_in_area > 0:

                restricted_frames += 1

                restricted_text = (
                    "RESTRICTED ALERT: "
                    f"{people_in_area} PERSON(S)"
                )

                restricted_color = (
                    0,
                    0,
                    255
                )

            else:

                restricted_text = (
                    f"People Count: "
                    f"{people_count}"
                )

                restricted_color = (
                    0,
                    255,
                    0
                )

            # ==================================================
            # 2. FIRE / SMOKE DETECTION
            # ==================================================

            fire_smoke_results = (
                fire_smoke_model(
                    frame,
                    conf=FIRE_SMOKE_CONFIDENCE,
                    verbose=False
                )
            )

            fire_smoke_result = (
                fire_smoke_results[0]
            )

            current_fire = 0
            current_smoke = 0

            # ==================================================
            # PROCESS FIRE/SMOKE BOXES
            # ==================================================

            for box in fire_smoke_result.boxes:

                class_id = int(
                    box.cls[0].item()
                )

                confidence = float(
                    box.conf[0].item()
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .int()
                    .cpu()
                    .tolist()
                )

                class_name = (
                    fire_smoke_model
                    .names[class_id]
                )

                # ------------------------------------------
                # FIRE
                # ------------------------------------------

                if class_name == "fire":

                    current_fire += 1
                    fire_raw_detections += 1

                    detection_color = (
                        0,
                        0,
                        255
                    )

                    label = (
                        f"FIRE "
                        f"{confidence:.2f}"
                    )

                # ------------------------------------------
                # SMOKE
                # ------------------------------------------

                elif class_name == "smoke":

                    current_smoke += 1
                    smoke_raw_detections += 1

                    detection_color = (
                        0,
                        165,
                        255
                    )

                    label = (
                        f"SMOKE "
                        f"{confidence:.2f}"
                    )

                else:

                    # Ignore nonfire and other
                    continue

                # ------------------------------------------
                # Draw detection
                # ------------------------------------------

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    detection_color,
                    2
                )

                cv2.putText(
                    annotated,
                    label,
                    (
                        x1,
                        max(y1 - 10, 20)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    detection_color,
                    2,
                    cv2.LINE_AA
                )

            # ==================================================
            # 3. FIRE / SMOKE TEMPORAL CONFIRMATION
            # ==================================================

            # ------------------------------------------
            # FIRE STREAK
            # ------------------------------------------

            if current_fire > 0:

                fire_streak += 1

            else:

                fire_streak = 0

                # Event has ended
                fire_event_active = False

            # ------------------------------------------
            # SMOKE STREAK
            # ------------------------------------------

            if current_smoke > 0:

                smoke_streak += 1

            else:

                smoke_streak = 0

                # Event has ended
                smoke_event_active = False

            # ==================================================
            # FIRE CONFIRMATION
            # ==================================================

            fire_confirmed = (
                fire_streak
                >= FIRE_SMOKE_CONFIRM_FRAMES
            )

            if (
                fire_confirmed
                and not fire_event_active
            ):

                fire_event_active = True

                fire_confirmed_events += 1

                print(
                    "\nFIRE CONFIRMED "
                    f"at frame {frame_count}"
                )

                save_fire_smoke_evidence(
                    annotated.copy(),
                    frame_count,
                    "fire"
                )

            # ==================================================
            # SMOKE CONFIRMATION
            # ==================================================

            smoke_confirmed = (
                smoke_streak
                >= FIRE_SMOKE_CONFIRM_FRAMES
            )

            if (
                smoke_confirmed
                and not smoke_event_active
            ):

                smoke_event_active = True

                smoke_confirmed_events += 1

                print(
                    "\nSMOKE CONFIRMED "
                    f"at frame {frame_count}"
                )

                save_fire_smoke_evidence(
                    annotated.copy(),
                    frame_count,
                    "smoke"
                )

            # ==================================================
            # FIRE / SMOKE STATUS
            # ==================================================

            if fire_confirmed:

                fire_smoke_text = (
                    "FIRE CONFIRMED"
                )

                fire_smoke_color = (
                    0,
                    0,
                    255
                )

            elif smoke_confirmed:

                fire_smoke_text = (
                    "SMOKE CONFIRMED"
                )

                fire_smoke_color = (
                    0,
                    165,
                    255
                )

            elif current_fire > 0:

                fire_smoke_text = (
                    "Fire detected - confirming..."
                )

                fire_smoke_color = (
                    0,
                    0,
                    255
                )

            elif current_smoke > 0:

                fire_smoke_text = (
                    "Smoke detected - confirming..."
                )

                fire_smoke_color = (
                    0,
                    165,
                    255
                )

            else:

                fire_smoke_text = (
                    "Fire/Smoke: None"
                )

                fire_smoke_color = (
                    0,
                    255,
                    0
                )

            # ==================================================
            # DISPLAY STATUS
            # ==================================================

            cv2.putText(
                annotated,
                restricted_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                restricted_color,
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                annotated,
                fire_smoke_text,
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                fire_smoke_color,
                2,
                cv2.LINE_AA
            )

            # ==================================================
            # WRITE FRAME
            # ==================================================

            writer.write(
                annotated
            )

            # ==================================================
            # PROGRESS
            # ==================================================

            if frame_count % 100 == 0:

                print(
                    f"Processed "
                    f"{frame_count}/"
                    f"{total_frames} frames..."
                )

    finally:

        cap.release()
        writer.release()

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("INTEGRATED PIPELINE COMPLETE")
    print("=" * 70)

    print(
        "Frames processed:",
        frame_count
    )

    print(
        "Maximum people detected:",
        max_people
    )

    print(
        "Restricted-area frames:",
        restricted_frames
    )

    print(
        "Raw fire detections:",
        fire_raw_detections
    )

    print(
        "Raw smoke detections:",
        smoke_raw_detections
    )

    print(
        "Confirmed fire events:",
        fire_confirmed_events
    )

    print(
        "Confirmed smoke events:",
        smoke_confirmed_events
    )

    print(
        "Output saved:",
        OUTPUT_PATH
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
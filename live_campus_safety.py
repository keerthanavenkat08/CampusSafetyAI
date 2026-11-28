from pathlib import Path
from datetime import datetime
import time
from collections import deque

import cv2
import torch
import numpy as np
from ultralytics import YOLO


# =========================
# PROJECT PATHS
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent

# CHANGE THIS PATH WHEN TESTING
VIDEO_PATH = ( 
    PROJECT_ROOT
    / "data"
    / "videos"
    / "campus.mp4"
)

YOLO_MODEL_PATH = (
    PROJECT_ROOT
    / "src"
    / "yolo11n.pt"
)

VIOLENCE_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "x3d_m_rwf2000_best.pth"
)

ALERTS_FOLDER = PROJECT_ROOT / "alerts"
RESULTS_FOLDER = PROJECT_ROOT / "results"

OUTPUT_PATH = (
    RESULTS_FOLDER
    / "live_campus_safety_output.mp4"
)


# =========================
# SETTINGS
# =========================

MODERATE_CROWD_THRESHOLD = 5
HIGH_CROWD_THRESHOLD = 10

NUM_FRAMES = 32
FRAME_SIZE = 224

ALERT_COOLDOWN = 5

# Predict violence every 16 frames
VIOLENCE_PREDICTION_INTERVAL = 16

# Number of recent predictions used for smoothing
SMOOTHING_WINDOW = 3


# =========================
# VIOLENCE DETECTOR
# =========================

class ViolenceDetector:

    def __init__(self):

        print("\nLoading trained X3D-M violence model...")

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        # Load X3D-M architecture
        self.model = torch.hub.load(
            "facebookresearch/pytorchvideo",
            "x3d_m",
            pretrained=False
        )

        # Change final layer to 2 classes
        self.model.blocks[5].proj = torch.nn.Linear(
            2048,
            2
        )

        # Load trained checkpoint
        checkpoint = torch.load(
            str(VIOLENCE_MODEL_PATH),
            map_location=self.device,
            weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(
            self.device
        )

        self.model.eval()

        print("Violence model loaded successfully! ✅")
        print("Device:", self.device)

        if "epoch" in checkpoint:
            print(
                "Best checkpoint epoch:",
                checkpoint["epoch"]
            )

        if "val_accuracy" in checkpoint:
            print(
                "Validation accuracy:",
                checkpoint["val_accuracy"]
            )


# =========================
# PREPROCESS VIDEO FRAMES
# =========================

def preprocess_frames(frames):

    processed_frames = []

    for frame in frames:

        frame = cv2.resize(
            frame,
            (FRAME_SIZE, FRAME_SIZE)
        )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = frame.astype(
            np.float32
        ) / 255.0

        processed_frames.append(frame)

    frames_array = np.array(
        processed_frames
    )

    # T, H, W, C -> C, T, H, W
    frames_array = np.transpose(
        frames_array,
        (3, 0, 1, 2)
    )

    # Add batch dimension
    frames_array = np.expand_dims(
        frames_array,
        axis=0
    )

    return torch.tensor(
        frames_array,
        dtype=torch.float32
    )


# =========================
# PREDICT VIOLENCE
# =========================

def predict_violence(
    detector,
    frames
):

    input_tensor = preprocess_frames(
        frames
    )

    input_tensor = input_tensor.to(
        detector.device
    )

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

    # IMPORTANT:
    # 0 = NonFight
    # 1 = Fight
    class_names = [
        "NonFight",
        "Fight"
    ]

    return (
        class_names[predicted_class],
        confidence
    )


# =========================
# MAIN PROGRAM
# =========================

def main():

    print("\n" + "=" * 60)
    print("CAMPUSSAFETYAI - INTEGRATED SAFETY SYSTEM")
    print("=" * 60)

    # -------------------------
    # CHECK FILES
    # -------------------------

    if not VIDEO_PATH.is_file():

        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not YOLO_MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"YOLO model not found: "
            f"{YOLO_MODEL_PATH}"
        )

    if not VIOLENCE_MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Violence model not found: "
            f"{VIOLENCE_MODEL_PATH}"
        )

    # -------------------------
    # CREATE FOLDERS
    # -------------------------

    ALERTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------
    # LOAD YOLO
    # -------------------------

    print("\nLoading YOLO model...")

    yolo_model = YOLO(
        str(YOLO_MODEL_PATH)
    )

    print(
        "YOLO model loaded successfully! ✅"
    )

    # -------------------------
    # LOAD VIOLENCE MODEL
    # -------------------------

    violence_detector = ViolenceDetector()

    # -------------------------
    # OPEN VIDEO
    # -------------------------

    print("\nOpening input video...")

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video"
        )

    success, first_frame = cap.read()

    if not success:

        raise RuntimeError(
            "Could not read first frame"
        )

    height, width = (
        first_frame.shape[:2]
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 30.0

    # Reset video
    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        0
    )

    print(
        "Video resolution:",
        width,
        "x",
        height
    )

    # -------------------------
    # AUTOMATIC RESTRICTED AREA
    # -------------------------

    rx1 = int(width * 0.35)
    ry1 = int(height * 0.25)

    rx2 = int(width * 0.65)
    ry2 = int(height * 0.85)

    print(
        "Restricted area:",
        (rx1, ry1),
        "to",
        (rx2, ry2)
    )

    # -------------------------
    # OUTPUT VIDEO
    # -------------------------

    writer = cv2.VideoWriter(

        str(OUTPUT_PATH),

        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),

        fps,

        (width, height)
    )

    # -------------------------
    # VIOLENCE FRAME BUFFER
    # -------------------------

    frame_buffer = deque(
        maxlen=NUM_FRAMES
    )

    current_violence_status = (
        "Analyzing..."
    )

    current_violence_confidence = 0.0

    # Store recent predictions
    violence_predictions = deque(
        maxlen=SMOOTHING_WINDOW
    )

    # -------------------------
    # ALERT VARIABLES
    # -------------------------

    last_restricted_alert = 0
    last_crowd_alert = 0
    last_violence_alert = 0

    # -------------------------
    # PROCESS VIDEO
    # -------------------------

    frame_count = 0

    print("\nSystem started! 🚀")
    print("Processing video...\n")

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_count += 1

        # Add frame to violence buffer
        frame_buffer.append(
            frame.copy()
        )

        # =================================
        # VIOLENCE DETECTION
        # =================================

        if (
            len(frame_buffer)
            == NUM_FRAMES

            and

            frame_count
            % VIOLENCE_PREDICTION_INTERVAL
            == 0
        ):

            new_status, new_confidence = (
                predict_violence(
                    violence_detector,
                    list(frame_buffer)
                )
            )

            # Save recent prediction
            violence_predictions.append(
                (
                    new_status,
                    new_confidence
                )
            )

            # Count Fight predictions
            fight_count = sum(
                1
                for status, confidence
                in violence_predictions
                if status == "Fight"
            )

            # Get Fight confidence values
            fight_confidences = [

                confidence

                for status, confidence

                in violence_predictions

                if status == "Fight"
            ]

            # -----------------------------
            # SMOOTH FINAL DECISION
            # -----------------------------

            if fight_count >= 2:

                current_violence_status = (
                    "Fight"
                )

                current_violence_confidence = (

                    sum(
                        fight_confidences
                    )

                    / len(
                        fight_confidences
                    )
                )

            else:

                current_violence_status = (
                    "NonFight"
                )

                nonfight_confidences = [

                    confidence

                    for status, confidence

                    in violence_predictions

                    if status == "NonFight"
                ]

                if nonfight_confidences:

                    current_violence_confidence = (

                        sum(
                            nonfight_confidences
                        )

                        / len(
                            nonfight_confidences
                        )
                    )

                else:

                    current_violence_confidence = (
                        new_confidence
                    )

            print(
                f"Frame {frame_count} | "
                f"Raw: {new_status} "
                f"{new_confidence:.2f}% | "
                f"Final: "
                f"{current_violence_status} "
                f"{current_violence_confidence:.2f}%"
            )

        # =================================
        # PERSON DETECTION
        # =================================

        results = yolo_model.track(

            frame,

            persist=True,

            classes=[0],

            conf=0.5,

            verbose=False
        )

        annotated_frame = frame.copy()

        # -------------------------
        # PERSON COUNT
        # -------------------------

        if results[0].boxes is not None:

            person_count = len(
                results[0].boxes
            )

        else:

            person_count = 0

        # -------------------------
        # CROWD STATUS
        # -------------------------

        if person_count >= HIGH_CROWD_THRESHOLD:

            crowd_status = "HIGH CROWD"
            crowd_alert = True

        elif person_count >= MODERATE_CROWD_THRESHOLD:

            crowd_status = "MODERATE CROWD"
            crowd_alert = True

        else:

            crowd_status = "NORMAL"
            crowd_alert = False

        # =================================
        # DRAW RESTRICTED AREA
        # =================================

        cv2.rectangle(

            annotated_frame,

            (rx1, ry1),

            (rx2, ry2),

            (0, 0, 255),

            2
        )

        cv2.putText(

            annotated_frame,

            "RESTRICTED AREA",

            (
                rx1,
                max(
                    20,
                    ry1 - 5
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.5,

            (0, 0, 255),

            2
        )

        # =================================
        # RESTRICTED AREA CHECK
        # =================================

        intrusion_detected = False

        if results[0].boxes is not None:

            for box in results[0].boxes:

                x1, y1, x2, y2 = (

                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                center_x = (
                    x1 + x2
                ) // 2

                # Bottom-center of person
                center_y = y2

                inside_area = (

                    rx1 <= center_x <= rx2

                    and

                    ry1 <= center_y <= ry2
                )

                if inside_area:

                    intrusion_detected = True

                    color = (
                        0,
                        0,
                        255
                    )

                    label = (
                        "RESTRICTED!"
                    )

                else:

                    color = (
                        0,
                        255,
                        0
                    )

                    label = (
                        "Person"
                    )

                cv2.rectangle(

                    annotated_frame,

                    (x1, y1),

                    (x2, y2),

                    color,

                    2
                )

                cv2.putText(

                    annotated_frame,

                    label,

                    (
                        x1,
                        max(
                            20,
                            y1 - 5
                        )
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.5,

                    color,

                    2
                )

        # =================================
        # DISPLAY INFORMATION
        # =================================

        cv2.putText(
            annotated_frame,
            f"People: {person_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Crowd: {crowd_status}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (
                (0, 0, 255)
                if crowd_alert
                else (0, 255, 0)
            ),
            2
        )

        # Violence colour
        if current_violence_status == "Fight":

            violence_color = (
                0,
                0,
                255
            )

        elif (
            current_violence_status
            == "NonFight"
        ):

            violence_color = (
                0,
                255,
                0
            )

        else:

            violence_color = (
                0,
                255,
                255
            )

        cv2.putText(
            annotated_frame,
            f"Violence: {current_violence_status}",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            violence_color,
            2
        )

        if (
            current_violence_status
            != "Analyzing..."
        ):

            cv2.putText(
                annotated_frame,
                f"Confidence: "
                f"{current_violence_confidence:.2f}%",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                violence_color,
                2
            )

        # Restricted status
        if intrusion_detected:

            restricted_text = (
                "RESTRICTED INTRUSION!"
            )

            restricted_color = (
                0,
                0,
                255
            )

        else:

            restricted_text = (
                "Restricted: Clear"
            )

            restricted_color = (
                0,
                255,
                0
            )

        cv2.putText(
            annotated_frame,
            restricted_text,
            (10, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            restricted_color,
            2
        )

        # =================================
        # ALERT SYSTEM
        # =================================

        current_time = time.time()

        # -------------------------
        # RESTRICTED ALERT
        # -------------------------

        if (
            intrusion_detected
            and
            current_time
            - last_restricted_alert
            > ALERT_COOLDOWN
        ):

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            alert_path = (
                ALERTS_FOLDER
                / f"restricted_alert_{timestamp}.jpg"
            )

            cv2.imwrite(
                str(alert_path),
                annotated_frame
            )

            print(
                "🚨 RESTRICTED ALERT SAVED:",
                alert_path.name
            )

            last_restricted_alert = (
                current_time
            )

        # -------------------------
        # CROWD ALERT
        # -------------------------

        if (
            crowd_alert
            and
            current_time
            - last_crowd_alert
            > ALERT_COOLDOWN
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

            print(
                "👥 CROWD ALERT SAVED:",
                alert_path.name
            )

            last_crowd_alert = (
                current_time
            )

        # -------------------------
        # VIOLENCE ALERT
        # -------------------------

        if (
            current_violence_status
            == "Fight"

            and

            current_time
            - last_violence_alert
            > ALERT_COOLDOWN
        ):

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            alert_path = (
                ALERTS_FOLDER
                / f"violence_alert_{timestamp}.jpg"
            )

            cv2.imwrite(
                str(alert_path),
                annotated_frame
            )

            print(
                "🚨 VIOLENCE ALERT SAVED:",
                alert_path.name
            )

            last_violence_alert = (
                current_time
            )

        # =================================
        # SAVE VIDEO
        # =================================

        writer.write(
            annotated_frame
        )

        # Progress
        if frame_count % 100 == 0:

            print(
                f"Processed "
                f"{frame_count} frames..."
            )

    # =================================
    # CLEANUP
    # =================================

    cap.release()

    writer.release()

    print("\n" + "=" * 60)
    print(
        "CAMPUS SAFETY SYSTEM COMPLETE"
    )
    print("=" * 60)

    print(
        "Frames processed:",
        frame_count
    )

    print(
        "Output saved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
import argparse
import json
import os
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorchvideo.models.hub import x3d_m
from ultralytics import YOLO


# ============================================================
# CampusSafetyAI - ONE-FILE DEMO ENGINE
#
# Runs the core AI pipeline from ONE command.
#
# Features:
#   1. Person detection + ByteTrack
#   2. Restricted-area detection
#   3. Crowd anomaly detection
#   4. Fire / smoke detection
#   5. ID-card detection
#   6. X3D-M violence detection
#   7. Event-level explainability
#   8. Unified incident JSON + evidence image
#   9. Security + Admin notification status
#
# NOTE:
# - This file is the core engine, not the final UI.
# - Real SMS delivery is intentionally kept as a notification
#   hook until a real SMS provider is configured.
# - Realtime X3D is experimental because the X3D model was
#   trained/evaluated using uniform sampling over a video.
# ============================================================


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PERSON_MODEL_PATH = (
    PROJECT_ROOT / "src" / "yolo11n.pt"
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

ID_CARD_MODEL_PATH = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "runs"
    / "detect"
    / "id_card_yolo11n"
    / "weights"
    / "best.pt"
)

X3D_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "x3d_m_rwf2000_best.pth"
)

DEFAULT_VIDEO = (
    PROJECT_ROOT / "data" / "videos" / "campus.mp4"
)

RESULTS_DIR = PROJECT_ROOT / "results"
ALERTS_DIR = PROJECT_ROOT / "alerts" / "incidents"
EVIDENCE_DIR = PROJECT_ROOT / "alerts" / "evidence"

OUTPUT_VIDEO = (
    RESULTS_DIR / "campus_safety_demo_output.mp4"
)


# ============================================================
# SETTINGS
# ============================================================

PERSON_CLASS_ID = 0
PERSON_CONFIDENCE = 0.25

FIRE_SMOKE_CONFIDENCE = 0.25
ID_CARD_CONFIDENCE = 0.25

CROWD_THRESHOLD = 5

# Temporary demo restricted area.
# UI-based polygon selection will replace this tomorrow.
RESTRICTED_X1_RATIO = 0.35
RESTRICTED_Y1_RATIO = 0.25
RESTRICTED_X2_RATIO = 0.65
RESTRICTED_Y2_RATIO = 0.85

# X3D realtime settings.
X3D_BUFFER_SIZE = 64
X3D_INFERENCE_STEP = 16
X3D_FRAMES = 32
X3D_FRAME_SIZE = 224

# Do not call a violence incident from one weak prediction.
X3D_FIGHT_THRESHOLD = 0.60
X3D_REQUIRED_STRONG_WINDOWS = 2

# Prevent repeated incident creation for the same
# event while the event remains active.
EVENT_COOLDOWN_FRAMES = 90


# ============================================================
# GENERAL HELPERS
# ============================================================

def ensure_directories():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_event_name(event_type):
    return event_type.lower().replace(" ", "_")


# ============================================================
# EXPLAINABLE AI
# ============================================================

def build_explanation(
    event_type,
    confidence,
    camera_id,
    location,
    evidence_path,
    frame_number,
    track_ids=None,
    details=None,
):
    """
    Event-level explainability.

    Important:
    This explains WHY the system raised the event using the
    detector/rule that actually triggered it. It does not
    claim hidden causes such as emotion or intent.
    """

    reasons = {
        "VIOLENCE": (
            "The X3D-M temporal classifier produced a Fight "
            "prediction from the observed video segment."
        ),
        "FIRE": (
            "The Fire/Smoke YOLO model detected a fire region "
            "in the observed frame."
        ),
        "SMOKE": (
            "The Fire/Smoke YOLO model detected a smoke region "
            "in the observed frame."
        ),
        "ID_CARD": (
            "The ID-card YOLO model detected an ID-card region "
            "in the observed frame."
        ),
        "RESTRICTED_AREA": (
            "A tracked person was detected inside the configured "
            "restricted zone."
        ),
        "CROWD_ANOMALY": (
            "The number of tracked people exceeded the configured "
            "crowd threshold."
        ),
    }

    event_type = event_type.upper()

    return {
        "event_type": event_type,
        "what_was_detected": event_type,
        "why_detected": reasons.get(
            event_type,
            "A configured campus-safety rule was triggered."
        ),
        "confidence_percent": round(float(confidence), 2),
        "camera_id": camera_id,
        "location": location,
        "timestamp": timestamp(),
        "evidence_path": (
            str(evidence_path)
            if evidence_path
            else None
        ),
        "frame_number": frame_number,
        "anonymous_track_ids": track_ids or [],
        "additional_details": details or {},
    }


# ============================================================
# UNIFIED ALERT ENGINE
# ============================================================

def create_incident(
    explanation,
    severity="MEDIUM",
):
    incident_id = (
        f"INC-{datetime.now().strftime('%Y%m%d')}-"
        f"{uuid.uuid4().hex[:8].upper()}"
    )

    incident = {
        "incident_id": incident_id,

        "event": {
            "type": explanation["event_type"],
            "severity": severity,
            "confidence_percent": explanation[
                "confidence_percent"
            ],
        },

        "explanation": {
            "what_was_detected": explanation[
                "what_was_detected"
            ],
            "why_detected": explanation[
                "why_detected"
            ],
            "additional_details": explanation[
                "additional_details"
            ],
        },

        "context": {
            "camera_id": explanation["camera_id"],
            "location": explanation["location"],
            "timestamp": explanation["timestamp"],
            "frame_number": explanation["frame_number"],
        },

        "evidence": {
            "path": explanation["evidence_path"],
        },

        "people": {
            "anonymous_track_ids": explanation[
                "anonymous_track_ids"
            ],
        },

        "notification": {
            "security": {
                "required": True,
                "status": "PENDING",
            },
            "admin": {
                "required": True,
                "status": "PENDING",
            },
        },

        "incident_status": "OPEN",
    }

    filepath = ALERTS_DIR / f"{incident_id}.json"

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(incident, file, indent=4)

    print("\n" + "=" * 68)
    print("🚨 CAMPUS SAFETY INCIDENT")
    print("=" * 68)
    print("Incident ID :", incident_id)
    print("Event       :", incident["event"]["type"])
    print("Severity    :", severity)
    print(
        "Confidence  :",
        f'{incident["event"]["confidence_percent"]:.2f}%'
    )
    print(
        "Why         :",
        incident["explanation"]["why_detected"]
    )
    print(
        "Camera      :",
        incident["context"]["camera_id"]
    )
    print(
        "Location    :",
        incident["context"]["location"]
    )
    print(
        "Evidence    :",
        incident["evidence"]["path"]
    )
    print("Security    : PENDING")
    print("Admin       : PENDING")
    print("Saved       :", filepath)
    print("=" * 68)

    return filepath


# ============================================================
# NOTIFICATION HOOK
# ============================================================

def notify_security_and_admin(incident_path):
    """
    Notification hook for the final application.

    Today's version records PENDING because real SMS/email
    credentials and provider integration are not configured.

    The dashboard tomorrow will read the same incident JSON.
    """

    print(
        "\n📢 Notification status: "
        "Security = PENDING | Admin = PENDING"
    )

    print(
        "   Real SMS provider integration will be configured "
        "separately."
    )

    return {
        "security": "PENDING",
        "admin": "PENDING",
        "incident": str(incident_path),
    }


# ============================================================
# EVIDENCE
# ============================================================

def save_evidence(frame, event_type, frame_number):
    filename = (
        f"{safe_event_name(event_type)}_"
        f"frame_{frame_number}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    )

    path = EVIDENCE_DIR / filename

    cv2.imwrite(str(path), frame)

    return path


# ============================================================
# X3D MODEL
# ============================================================

class X3DViolenceModel:

    def __init__(self, checkpoint_path):
        print("\nLoading X3D-M violence model...")

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.num_frames = X3D_FRAMES
        self.frame_size = X3D_FRAME_SIZE

        self.model = x3d_m(pretrained=False)

        in_features = (
            self.model.blocks[-1]
            .proj
            .in_features
        )

        self.model.blocks[-1].proj = nn.Linear(
            in_features,
            2
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(
            self.device
        )

        self.model.eval()

        print("✅ X3D-M loaded")
        print("Device:", self.device)
        print(
            "Validation accuracy:",
            checkpoint.get(
                "val_accuracy",
                "unknown"
            )
        )

    @staticmethod
    def sample_uniform(frames, num_frames):
        if len(frames) >= num_frames:
            indices = torch.linspace(
                0,
                len(frames) - 1,
                num_frames,
            ).long()

            return [
                frames[int(index)]
                for index in indices
            ]

        result = list(frames)

        while len(result) < num_frames:
            result.append(result[-1])

        return result

    def preprocess(self, frames):
        processed = []

        for frame in frames:
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            rgb = cv2.resize(
                rgb,
                (
                    self.frame_size,
                    self.frame_size,
                ),
            )

            rgb = (
                rgb.astype(np.float32)
                / 255.0
            )

            processed.append(rgb)

        array = np.asarray(
            processed,
            dtype=np.float32
        )

        # T,H,W,C -> C,T,H,W
        array = np.transpose(
            array,
            (3, 0, 1, 2)
        )

        # batch dimension
        array = np.expand_dims(
            array,
            axis=0
        )

        return torch.from_numpy(
            array
        )

    def predict(self, frames):
        sampled = self.sample_uniform(
            frames,
            self.num_frames
        )

        tensor = self.preprocess(
            sampled
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.softmax(
                outputs,
                dim=1
            )

        nonfight_probability = (
            float(probabilities[0, 0].item())
        )

        fight_probability = (
            float(probabilities[0, 1].item())
        )

        if fight_probability >= nonfight_probability:
            label = "Fight"
            confidence = fight_probability
        else:
            label = "NonFight"
            confidence = nonfight_probability

        return (
            label,
            confidence,
            fight_probability,
        )


# ============================================================
# MASTER SAFETY APPLICATION
# ============================================================

class CampusSafetyEngine:

    def __init__(
        self,
        source,
        camera_id="CAM-01",
        location="Demo Environment",
    ):
        self.source = source
        self.camera_id = camera_id
        self.location = location

        print("\n" + "=" * 68)
        print("CampusSafetyAI - ONE FILE CORE ENGINE")
        print("=" * 68)

        self.check_models()
        ensure_directories()

        print("\nLoading detection models...")

        self.person_model = YOLO(
            str(PERSON_MODEL_PATH)
        )

        print("✅ Person + ByteTrack model loaded")

        self.fire_smoke_model = YOLO(
            str(FIRE_SMOKE_MODEL_PATH)
        )

        print("✅ Fire/Smoke model loaded")

        self.id_card_model = YOLO(
            str(ID_CARD_MODEL_PATH)
        )

        print("✅ ID-card model loaded")

        self.x3d = X3DViolenceModel(
            X3D_CHECKPOINT_PATH
        )

        # Rolling frame buffer for X3D.
        self.frame_buffer = deque(
            maxlen=X3D_BUFFER_SIZE
        )

        self.frame_count = 0
        self.max_people = 0

        self.fire_streak = 0
        self.smoke_streak = 0
        self.violence_streak = 0

        self.last_incident_frame = {}

        self.running = True

    # ========================================================
    # MODEL CHECK
    # ========================================================

    @staticmethod
    def check_models():

        required = {
            "Person model":
                PERSON_MODEL_PATH,
            "Fire/Smoke model":
                FIRE_SMOKE_MODEL_PATH,
            "ID-card model":
                ID_CARD_MODEL_PATH,
            "X3D checkpoint":
                X3D_CHECKPOINT_PATH,
        }

        for name, path in required.items():

            if not path.is_file():
                raise FileNotFoundError(
                    f"{name} not found:\n{path}"
                )

    # ========================================================
    # INCIDENT COOLDOWN
    # ========================================================

    def can_create_incident(
        self,
        event_type,
    ):
        last_frame = self.last_incident_frame.get(
            event_type
        )

        if last_frame is None:
            return True

        return (
            self.frame_count - last_frame
            >= EVENT_COOLDOWN_FRAMES
        )

    def mark_incident(
        self,
        event_type,
    ):
        self.last_incident_frame[
            event_type
        ] = self.frame_count

    # ========================================================
    # CREATE REAL EVENT
    # ========================================================

    def raise_event(
        self,
        event_type,
        confidence,
        severity,
        annotated_frame,
        track_ids=None,
        details=None,
    ):
        if not self.can_create_incident(
            event_type
        ):
            return None

        evidence_path = save_evidence(
            annotated_frame,
            event_type,
            self.frame_count,
        )

        explanation = build_explanation(
            event_type=event_type,
            confidence=confidence,
            camera_id=self.camera_id,
            location=self.location,
            evidence_path=evidence_path,
            frame_number=self.frame_count,
            track_ids=track_ids,
            details=details,
        )

        incident_path = create_incident(
            explanation,
            severity=severity,
        )

        notify_security_and_admin(
            incident_path
        )

        self.mark_incident(
            event_type
        )

        return incident_path

    # ========================================================
    # PERSON + TRACKING
    # ========================================================

    def process_people(self, frame, annotated):
        results = self.person_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            conf=PERSON_CONFIDENCE,
            verbose=False,
        )

        result = results[0]

        people_count = 0
        people_in_area = 0
        track_ids = []

        height, width = frame.shape[:2]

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

        cv2.rectangle(
            annotated,
            (rx1, ry1),
            (rx2, ry2),
            (0, 0, 255),
            2,
        )

        cv2.putText(
            annotated,
            "RESTRICTED AREA",
            (
                rx1,
                max(20, ry1 - 8)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        if result.boxes.id is not None:

            boxes = (
                result.boxes
                .xyxy
                .int()
                .cpu()
                .tolist()
            )

            ids = (
                result.boxes
                .id
                .int()
                .cpu()
                .tolist()
            )

            people_count = len(ids)
            track_ids = [
                int(track_id)
                for track_id in ids
            ]

            self.max_people = max(
                self.max_people,
                people_count
            )

            for box, track_id in zip(
                boxes,
                ids
            ):
                x1, y1, x2, y2 = box

                center_x = (
                    x1 + x2
                ) // 2

                center_y = y2

                inside = (
                    rx1 <= center_x <= rx2
                    and
                    ry1 <= center_y <= ry2
                )

                if inside:
                    people_in_area += 1
                    color = (
                        0,
                        0,
                        255
                    )
                    label = (
                        f"Person {track_id} "
                        f"RESTRICTED"
                    )
                else:
                    color = (
                        0,
                        255,
                        0
                    )
                    label = (
                        f"Person {track_id}"
                    )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                cv2.putText(
                    annotated,
                    label,
                    (
                        x1,
                        max(18, y1 - 6)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

                cv2.circle(
                    annotated,
                    (
                        center_x,
                        center_y
                    ),
                    4,
                    color,
                    -1,
                )

        # Restricted-area rule
        if people_in_area > 0:

            self.raise_event(
                event_type="RESTRICTED_AREA",
                confidence=100.0,
                severity="HIGH",
                annotated_frame=annotated,
                track_ids=track_ids,
                details={
                    "rule":
                        "Tracked person's bottom-center "
                        "point was inside the configured "
                        "restricted rectangle.",
                    "people_in_area":
                        people_in_area,
                    "restricted_area_ratios": [
                        RESTRICTED_X1_RATIO,
                        RESTRICTED_Y1_RATIO,
                        RESTRICTED_X2_RATIO,
                        RESTRICTED_Y2_RATIO,
                    ],
                },
            )

        return (
            people_count,
            people_in_area,
            track_ids,
        )

    # ========================================================
    # CROWD
    # ========================================================

    def process_crowd(
        self,
        annotated,
        people_count,
        track_ids,
    ):
        if people_count > CROWD_THRESHOLD:

            cv2.putText(
                annotated,
                f"CROWD ALERT: {people_count}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

            self.raise_event(
                event_type="CROWD_ANOMALY",
                confidence=100.0,
                severity="MEDIUM",
                annotated_frame=annotated,
                track_ids=track_ids,
                details={
                    "rule":
                        "People count exceeded the "
                        "configured crowd threshold.",
                    "people_count":
                        people_count,
                    "threshold":
                        CROWD_THRESHOLD,
                },
            )

        else:

            cv2.putText(
                annotated,
                f"People Count: {people_count}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    # ========================================================
    # FIRE / SMOKE
    # ========================================================

    def process_fire_smoke(
        self,
        frame,
        annotated,
    ):
        results = self.fire_smoke_model(
            frame,
            conf=FIRE_SMOKE_CONFIDENCE,
            verbose=False,
        )

        result = results[0]

        current_fire = []
        current_smoke = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(
                    box.cls[0].item()
                )

                confidence = float(
                    box.conf[0].item()
                )

                class_name = (
                    self.fire_smoke_model
                    .names[class_id]
                )

                if class_name not in (
                    "fire",
                    "smoke",
                ):
                    continue

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .int()
                    .cpu()
                    .tolist()
                )

                if class_name == "fire":

                    current_fire.append(
                        confidence
                    )

                    color = (
                        0,
                        0,
                        255
                    )

                    label = (
                        f"FIRE "
                        f"{confidence * 100:.1f}%"
                    )

                else:

                    current_smoke.append(
                        confidence
                    )

                    color = (
                        0,
                        165,
                        255
                    )

                    label = (
                        f"SMOKE "
                        f"{confidence * 100:.1f}%"
                    )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2,
                )

                cv2.putText(
                    annotated,
                    label,
                    (
                        x1,
                        max(18, y1 - 6)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        # Temporal confirmation
        if current_fire:
            self.fire_streak += 1
        else:
            self.fire_streak = 0

        if current_smoke:
            self.smoke_streak += 1
        else:
            self.smoke_streak = 0

        if (
            self.fire_streak
            >= 3
        ):

            self.raise_event(
                event_type="FIRE",
                confidence=max(
                    current_fire
                ) * 100,
                severity="CRITICAL",
                annotated_frame=annotated,
                details={
                    "confirmation_frames":
                        self.fire_streak,
                    "model":
                        "YOLO11n-SmokeFire",
                },
            )

        elif (
            self.smoke_streak
            >= 3
        ):

            self.raise_event(
                event_type="SMOKE",
                confidence=max(
                    current_smoke
                ) * 100,
                severity="HIGH",
                annotated_frame=annotated,
                details={
                    "confirmation_frames":
                        self.smoke_streak,
                    "model":
                        "YOLO11n-SmokeFire",
                },
            )

        # Status
        if current_fire:
            status = (
                "FIRE DETECTED"
                if self.fire_streak < 3
                else "FIRE CONFIRMED"
            )
            color = (0, 0, 255)

        elif current_smoke:
            status = (
                "SMOKE DETECTED"
                if self.smoke_streak < 3
                else "SMOKE CONFIRMED"
            )
            color = (0, 165, 255)

        else:
            status = "Fire/Smoke: None"
            color = (0, 255, 0)

        cv2.putText(
            annotated,
            status,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    # ========================================================
    # ID CARD
    # ========================================================

    def process_id_card(
        self,
        frame,
        annotated,
    ):
        results = self.id_card_model(
            frame,
            conf=ID_CARD_CONFIDENCE,
            verbose=False,
        )

        result = results[0]
        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                confidence = float(
                    box.conf[0].item()
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .int()
                    .cpu()
                    .tolist()
                )

                detections.append(
                    {
                        "confidence":
                            confidence,
                        "bbox": [
                            x1,
                            y1,
                            x2,
                            y2,
                        ],
                    }
                )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2,
                )

                cv2.putText(
                    annotated,
                    f"ID-CARD "
                    f"{confidence * 100:.1f}%",
                    (
                        x1,
                        max(18, y1 - 6)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2,
                    cv2.LINE_AA,
                )

        # ID-card detection is informational by default.
        # It creates an incident here so the Explainable AI +
        # Alert Engine path can be demonstrated. In the final
        # application this event policy can be changed depending
        # on the campus use-case.
        if detections:

            best = max(
                detections,
                key=lambda item:
                item["confidence"]
            )

            self.raise_event(
                event_type="ID_CARD",
                confidence=(
                    best["confidence"]
                    * 100
                ),
                severity="LOW",
                annotated_frame=annotated,
                details={
                    "model":
                        "YOLO11n-ID-card",
                    "bounding_box":
                        best["bbox"],
                },
            )

        return detections

    # ========================================================
    # VIOLENCE / X3D
    # ========================================================

    def process_violence(
        self,
        annotated,
    ):
        # X3D needs a temporal sequence.
        # We keep the rolling 64-frame buffer and use
        # uniform sampling of 32 frames from it.

        if len(self.frame_buffer) < X3D_BUFFER_SIZE:
            return None

        if (
            self.frame_count
            % X3D_INFERENCE_STEP
            != 0
        ):
            return None

        label, confidence, fight_probability = (
            self.x3d.predict(
                list(self.frame_buffer)
            )
        )

        # Repeated strong Fight evidence.
        if fight_probability >= X3D_FIGHT_THRESHOLD:
            self.violence_streak += 1
        else:
            self.violence_streak = 0

        cv2.putText(
            annotated,
            (
                f"Violence: {label} "
                f"| Fight "
                f"{fight_probability * 100:.1f}%"
            ),
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (
                0,
                0,
                255
            )
            if label == "Fight"
            else (
                0,
                255,
                0
            ),
            2,
            cv2.LINE_AA,
        )

        if (
            self.violence_streak
            >= X3D_REQUIRED_STRONG_WINDOWS
        ):

            self.raise_event(
                event_type="VIOLENCE",
                confidence=(
                    fight_probability
                    * 100
                ),
                severity="CRITICAL",
                annotated_frame=annotated,
                details={
                    "model":
                        "X3D-M",
                    "classification":
                        label,
                    "fight_probability":
                        round(
                            fight_probability
                            * 100,
                            2,
                        ),
                    "confidence":
                        round(
                            confidence
                            * 100,
                            2,
                        ),
                    "frames_used":
                        X3D_FRAMES,
                    "rolling_buffer":
                        X3D_BUFFER_SIZE,
                    "strong_windows":
                        self.violence_streak,
                    "threshold":
                        X3D_FIGHT_THRESHOLD,
                },
            )

        return {
            "label": label,
            "confidence": confidence,
            "fight_probability":
                fight_probability,
        }

    # ========================================================
    # DISPLAY SUMMARY
    # ========================================================

    def draw_header(
        self,
        annotated,
        people_count,
    ):
        cv2.putText(
            annotated,
            "CampusSafetyAI",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            annotated,
            (
                f"People: {people_count} | "
                f"Frame: {self.frame_count}"
            ),
            (10, annotated.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # ========================================================
    # RUN
    # ========================================================

    def run(self):

        print("\nOpening source:")

        if isinstance(self.source, int):
            print("Webcam index:", self.source)
        else:
            print("Video:", self.source)

        cap = cv2.VideoCapture(
            self.source
        )

        if not cap.isOpened():

            if isinstance(self.source, int):
                raise RuntimeError(
                    "Could not open webcam. "
                    "Your WSL environment may not expose "
                    "the Windows webcam. Run this same file "
                    "from Windows Python or use a video path "
                    "with --source."
                )

            raise RuntimeError(
                f"Could not open source: {self.source}"
            )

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

        writer = None

        # For file-based testing, save an output video.
        # For webcam mode, an output video is optional.
        if not isinstance(self.source, int):
            writer = cv2.VideoWriter(
                str(OUTPUT_VIDEO),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

        print(
            f"\nSource resolution: {width}x{height}"
        )
        print("Press Q to stop.")
        print("Press ESC to stop.\n")

        start_time = time.perf_counter()

        try:

            while self.running:

                success, frame = cap.read()

                if not success:
                    break

                self.frame_count += 1

                annotated = frame.copy()

                self.frame_buffer.append(
                    frame.copy()
                )

                # Person + tracking + restricted
                (
                    people_count,
                    people_in_area,
                    track_ids,
                ) = self.process_people(
                    frame,
                    annotated,
                )

                # Crowd
                self.process_crowd(
                    annotated,
                    people_count,
                    track_ids,
                )

                # Fire/smoke
                self.process_fire_smoke(
                    frame,
                    annotated,
                )

                # ID-card
                self.process_id_card(
                    frame,
                    annotated,
                )

                # Violence
                self.process_violence(
                    annotated
                )

                self.draw_header(
                    annotated,
                    people_count,
                )

                if writer is not None:
                    writer.write(
                        annotated
                    )

        finally:
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

        elapsed = (
            time.perf_counter()
            - start_time
        )

        processing_fps = (
            self.frame_count / elapsed
            if elapsed
            else 0.0
        )

        print("\n" + "=" * 68)
        print("CampusSafetyAI CORE ENGINE COMPLETE")
        print("=" * 68)
        print(
            "Frames processed:",
            self.frame_count
        )
        print(
            "Maximum people:",
            self.max_people
        )
        print(
            "Processing FPS:",
            f"{processing_fps:.2f}"
        )

        if writer is not None:
            print(
                "Output video:",
                OUTPUT_VIDEO
            )

        print(
            "Incident directory:",
            ALERTS_DIR
        )
        print("=" * 68)


# ============================================================
# COMMAND LINE
# ============================================================

def parse_source(value):
    """
    Allow:
        --source 0
        --source 1
        --source /path/to/video.mp4
    """
    try:
        return int(value)
    except ValueError:
        return value


def main():

    parser = argparse.ArgumentParser(
        description=(
            "CampusSafetyAI one-file core detection engine"
        )
    )

    parser.add_argument(
        "--source",
        default="0",
        help=(
            "Webcam index such as 0, "
            "or a video path. Default: 0"
        ),
    )

    parser.add_argument(
        "--camera-id",
        default="CAM-01",
        help="Camera identifier"
    )

    parser.add_argument(
        "--location",
        default="Demo Environment",
        help="Camera/location name"
    )

    args = parser.parse_args()

    source = parse_source(
        args.source
    )

    engine = CampusSafetyEngine(
        source=source,
        camera_id=args.camera_id,
        location=args.location,
    )

    engine.run()


if __name__ == "__main__":
    main()

import argparse
import json
import os
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
    PROJECT_ROOT / "models" / "yolo11n.pt"
)

FIRE_SMOKE_MODEL_PATH = (
    PROJECT_ROOT / "models" / "fire_smoke_best.pt"
)

ID_CARD_MODEL_PATH = (
    PROJECT_ROOT / "models" / "id_card_best.pt"
)

POSE_MODEL_PATH = (
    PROJECT_ROOT / "models" / "yolo11n-pose.pt"
)

X3D_CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "x3d_m_rwf2000_best.pth"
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

FIRE_CONFIDENCE = 0.60
SMOKE_CONFIDENCE = 0.60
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
X3D_FIGHT_THRESHOLD = 0.52
X3D_REQUIRED_STRONG_WINDOWS = 3

# Prevent repeated incident creation for the same
# event while the event remains active.
EVENT_COOLDOWN_FRAMES = 90

# SMTP can take several seconds; keep it off the webcam frame loop.
_NOTIFICATION_EXECUTOR = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="campus-safety-notify",
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def ensure_directories():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def update_live_frame(frame):
    """Publish live frames safely, handling temporary Windows file locks."""
    import time

    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return False

    live_frame_path = PROJECT_ROOT / "alerts" / "live_frame.jpg"
    live_frame_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = live_frame_path.with_name(
        f"{live_frame_path.stem}.{os.getpid()}.tmp.jpg"
    )

    try:
        temp_path.write_bytes(encoded.tobytes())

        for attempt in range(10):
            try:
                os.replace(temp_path, live_frame_path)
                return True
            except PermissionError:
                time.sleep(0.1)

        print("[WARNING] Live frame locked. Skipping this frame.")
        return False

    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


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
            "Possible physical fighting was detected in the monitored "
            "area. Security staff should review the camera footage "
            "and verify the situation."
        ),
        "FIRE": (
            "A possible fire was detected in the monitored area. "
            "Security staff should immediately inspect the location "
            "and follow fire-safety procedures."
        ),
        "SMOKE": (
            "Smoke was detected in the monitored area. Security staff "
            "should inspect the location and identify its source."
        ),
        "ID_CARD": (
            "An ID card was detected in the estimated chest area "
            "of a tracked person."
        ),
        "ID_CARD_MISSING": (
            "A person was observed without a visible ID card for "
            "30 consecutive frames. Security staff should verify "
            "the person's identification."
        ),
        "RESTRICTED_AREA": (
            "A person entered the designated restricted area. "
            "Security staff should verify whether the entry was authorised."
        ),
        "CROWD_ANOMALY": (
            "The number of people in the monitored area exceeded "
            "the configured crowd limit. Security staff should "
            "check the area."
        ),
    }

    event_type = event_type.upper()

    return {
        "event_type": event_type,
        "what_was_detected": {
            "VIOLENCE": "Possible physical altercation",
            "FIRE": "Fire detected",
            "SMOKE": "Smoke detected",
            "ID_CARD": "ID card detected",
            "ID_CARD_MISSING": "ID card missing",
            "RESTRICTED_AREA": "Restricted-area entry",
            "CROWD_ANOMALY": "Crowd limit exceeded",
        }.get(event_type, event_type.replace("_", " ").title()),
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
    """Send an incident through the configured Gmail service and persist results."""
    incident_path = Path(incident_path)

    try:
        import notification_service

        with incident_path.open("r", encoding="utf-8") as file:
            incident = json.load(file)

        result = notification_service.notify_security_and_admin(incident)
        notification_service.update_incident_status(
            incident_path,
            result,
        )

        print()
        print("GMAIL NOTIFICATION RESULTS")
        print("Security:", result.get("security", "UNKNOWN"))
        print("Admin:", result.get("admin", "UNKNOWN"))
        print("Log:", result.get("log", "Not written"))
        return result

    except Exception as error:
        print(f"NOTIFICATION WORKER ERROR for {incident_path.name}: {error}")
        # Keep the incident record truthful even when the service itself fails.
        try:
            with incident_path.open("r", encoding="utf-8") as file:
                incident = json.load(file)
            notification = incident.setdefault("notification", {})
            for role in ("security", "admin"):
                role_data = notification.setdefault(role, {})
                role_data["required"] = True
                role_data["status"] = "FAILED"
            notification["error"] = str(error)
            notification["last_attempt_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            temp_path = incident_path.with_name(
                incident_path.name + f".{os.getpid()}.tmp"
            )
            with temp_path.open("w", encoding="utf-8") as file:
                json.dump(incident, file, indent=4)
            os.replace(temp_path, incident_path)
        except Exception as write_error:
            print(f"Could not record notification failure: {write_error}")
        return {"security": "FAILED", "admin": "FAILED", "error": str(error)}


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


def save_evidence_video(frames, event_type, frame_number):
    if not frames:
        return None

    filename = (
        f"{safe_event_name(event_type)}_"
        f"frame_{frame_number}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    )

    path = EVIDENCE_DIR / filename

    first_frame = frames[0]
    height, width = first_frame.shape[:2]

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (width, height),
    )

    if not writer.isOpened():
        print("❌ Evidence video writer failed:", path)
        return None

    try:
        for frame in frames:
            if frame is not None:
                writer.write(frame)
    finally:
        writer.release()

    print("✅ Evidence video saved:", path)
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

        # Fire/smoke weights were not part of the uploaded archive.
        # Keep the other safety modules usable and clearly report this
        # optional detector as unavailable until its trained weight is copied in.
        if any(path.is_file() for path in FIRE_SMOKE_MODEL_CANDIDATES):
            selected_fire_model = next(
                path for path in FIRE_SMOKE_MODEL_CANDIDATES if path.is_file()
            )
            self.fire_smoke_model = YOLO(str(selected_fire_model))
            print("✅ Fire/Smoke model loaded:", selected_fire_model)
        else:
            self.fire_smoke_model = None
            print("⚠️ Fire/Smoke model NOT loaded: trained best.pt is missing.")
            print("   Copy the trained checkpoint to one of these locations:")
            for candidate in FIRE_SMOKE_MODEL_CANDIDATES:
                print("  -", candidate)

        self.id_card_model = YOLO(
            str(ID_CARD_MODEL_PATH)
        )

        print("✅ ID-card model loaded")

        self.pose_model = YOLO(
            str(POSE_MODEL_PATH)
        )

        print("✅ Pose model loaded")

        self.x3d = X3DViolenceModel(
            X3D_CHECKPOINT_PATH
        )

        # Rolling frame buffer for X3D.
        self.frame_buffer = deque(
            maxlen=X3D_BUFFER_SIZE
        )

        self.frame_count = 0
        self.restricted_rect = None
        self.max_people = 0

        self.fire_streak = 0
        self.smoke_streak = 0
        self.violence_streak = 0

        # Pose state for violence confirmation
        self.pose_prev_points = {}
        self.pose_prev_boxes = {}
        self.pose_motion = 0.0
        self.pose_motion_streak = 0
        self.pose_support = False
        self.pose_count = 0
        self.violence_label = "WARMING_UP"
        self.violence_probability = 0.0
        self.restricted_area_active = False
        self.crowd_detected = False
        self.fire_detected = False
        self.smoke_detected = False
        self.id_card_detected = False

        # Per-person ID-card compliance tracking
        self.id_card_missing_streak = {}
        self.id_card_compliance = {}
        self.id_card_missing_threshold = 30

        self.last_incident_frame = {}

        self.running = True
    # ========================================================
    # MODEL CHECK
    # ========================================================

    @staticmethod
    def check_models():

        required = {
            "Person model": (PERSON_MODEL_PATH,),
            "ID-card model": ID_CARD_MODEL_CANDIDATES,
            "X3D checkpoint": (X3D_CHECKPOINT_PATH,),
            "Pose model": (POSE_MODEL_PATH,),
        }

        for name, candidates in required.items():
            if not any(path.is_file() for path in candidates):
                candidate_text = "\n".join(str(path) for path in candidates)
                raise FileNotFoundError(
                    f"{name} not found. Checked these locations:\n{candidate_text}"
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

        save_evidence_video(
            list(self.frame_buffer),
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

        # Mark immediately so the same active event is not queued repeatedly.
        self.mark_incident(event_type)

        try:
            _NOTIFICATION_EXECUTOR.submit(
                notify_security_and_admin,
                incident_path,
            )
        except RuntimeError:
            # Fallback during interpreter shutdown only.
            notify_security_and_admin(incident_path)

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
        self.person_boxes = []

        height, width = frame.shape[:2]

        # User-selected restricted zone
        if self.restricted_rect is not None:
            rx1, ry1, rx2, ry2 = self.restricted_rect

            cv2.rectangle(
                annotated,
                (rx1, ry1),
                (rx2, ry2),
                (0, 0, 255),
                1,
            )

            cv2.putText(
                annotated,
                "RESTRICTED",
                (
                    rx1 + 2,
                    min(height - 3, ry1 + 10)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            self.restricted_area_active = False       
        if result.boxes is not None and len(result.boxes) > 0:

            boxes = (
                result.boxes.xyxy
                .int()
                .cpu()
                .tolist()
            )

            if result.boxes.id is not None:
                ids = (
                    result.boxes.id
                    .int()
                    .cpu()
                    .tolist()
                )
            else:
                ids = [None] * len(boxes)

            people_count = len(boxes)

            track_ids = [
                int(track_id)
                for track_id in ids
                if track_id is not None
            ]

            self.max_people = max(
                self.max_people,
                people_count
            )

            for detection_index, (box, track_id) in enumerate(
                zip(boxes, ids)
            ):
                person_label = (
                    str(track_id)
                    if track_id is not None
                    else f"D{detection_index + 1}"
                )
                x1, y1, x2, y2 = box
                
                self.person_boxes.append({
                    "track_id": int(track_id) if track_id is not None else None,
                    "bbox": (x1, y1, x2, y2),
                })

                center_x = (
                    x1 + x2
                ) // 2

                center_y = y2

                inside = (
                    self.restricted_rect is not None
                    and rx1 <= center_x <= rx2
                    and ry1 <= center_y <= ry2
                )                
                if inside:
                    people_in_area += 1
                    color = (
                        0,
                        0,
                        255
                    )
                    label = (
                        f"Person {person_label} "
                        f"RESTRICTED"
                    )
                else:
                    color = (
                        0,
                        255,
                        0
                    )
                    label = (
                        f"Person {person_label}"
                    )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color,
                    1,
                )

                short_label = f"P-{person_label}"

                label_y = max(
                    12,
                    y1 - 3
                )

                cv2.putText(
                    annotated,
                    short_label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.28,
                    color,
                    1,
                    cv2.LINE_AA,
                )

                cv2.circle(
                    annotated,
                    (center_x, center_y),
                    2,
                    color,
                    -1,
                )

        # Persist the current zone state for live dashboard telemetry.
        self.restricted_area_active = people_in_area > 0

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
                        "Detected person's bottom-center "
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

        # Save people count beside the project.
        people_count_path = PROJECT_ROOT / "alerts" / "people_count.txt"
        people_count_path.parent.mkdir(parents=True, exist_ok=True)

        with people_count_path.open("w", encoding="utf-8") as file:
            file.write(str(people_count))

        return (
            people_count,
            people_in_area,
            track_ids,
        )    
    def process_pose(
        self,
        frame,
        annotated,
    ):
        results = self.pose_model.track(
            source=frame,
            conf=0.20,
            classes=[0],
            persist=True,
            verbose=False,
        )

        self.pose_motion = 0.0
        self.pose_support = False
        self.pose_count = 0
        self.pose_boxes = []

        if not results:
            self.pose_prev_points = {}
            self.pose_prev_boxes = {}
            self.pose_motion_streak = 0
            return annotated, 0

        result = results[0]
        if result.keypoints is not None:
            try:
                self.pose_count = len(result.keypoints.xy)
            except Exception:
                self.pose_count = 0

        if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
            self.pose_prev_points = {}
            self.pose_prev_boxes = {}
            self.pose_motion_streak = 0
            return annotated, self.pose_count

        xy = result.keypoints.xy.detach().cpu().numpy()
        if result.keypoints.conf is not None:
            kp_conf = result.keypoints.conf.detach().cpu().numpy()
        else:
            kp_conf = None

        boxes = result.boxes.xyxy.detach().cpu().numpy()
        self.pose_boxes = [tuple(map(float, box)) for box in boxes]

        ids = None
        if result.boxes.id is not None:
            ids = result.boxes.id.detach().cpu().numpy().astype(int)

        def box_iou(a, b):
            ax1, ay1, ax2, ay2 = map(float, a)
            bx1, by1, bx2, by2 = map(float, b)
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - intersection
            return intersection / union if union > 0 else 0.0

        current_points = {}
        current_boxes = {}
        motions = []
        used_previous = set()

        for index, points in enumerate(xy):
            if kp_conf is not None:
                visible = kp_conf[index] >= 0.5
            else:
                visible = np.ones(len(points), dtype=bool)

            if int(visible.sum()) < 5:
                continue

            box = boxes[index]
            key = int(ids[index]) if ids is not None and index < len(ids) else None

            # Exact track ID is preferred. If IDs are absent or changed,
            # associate the detection with the previous frame using box IoU.
            if key is None or key not in self.pose_prev_points:
                best_key = None
                best_iou = 0.10
                for previous_key, previous_box in self.pose_prev_boxes.items():
                    if previous_key in used_previous:
                        continue
                    overlap = box_iou(box, previous_box)
                    if overlap > best_iou:
                        best_iou = overlap
                        best_key = previous_key
                if best_key is not None:
                    key = best_key
                elif key is None:
                    key = f"fallback_{index}"

            previous = self.pose_prev_points.get(key)
            if previous is not None and previous.shape == points.shape:
                box_w = float(box[2] - box[0])
                box_h = float(box[3] - box[1])
                scale = max(1.0, float(np.hypot(box_w, box_h)))
                displacement = np.linalg.norm(
                    points[visible] - previous[visible],
                    axis=1,
                )
                if displacement.size:
                    motions.append(float(np.mean(displacement) / scale))

            current_points[key] = points.copy()
            current_boxes[key] = box.copy()
            used_previous.add(key)

        self.pose_prev_points = current_points
        self.pose_prev_boxes = current_boxes

        if motions:
            self.pose_motion = float(np.mean(motions))

        support_now = (
            self.pose_count >= 2
            and self.pose_motion >= 0.03
        )
        if support_now:
            self.pose_motion_streak += 1
        else:
            self.pose_motion_streak = 0

        self.pose_support = self.pose_motion_streak >= 3

        annotated = result.plot(
            img=annotated,
            boxes=False,
            labels=False,
            kpt_radius=2,
            kpt_line=True,
        )

        cv2.putText(
            annotated,
            (
                f"POSE: {self.pose_count} "
                f"MOTION: {self.pose_motion:.3f} "
                f"SUPPORT: {'YES' if self.pose_support else 'NO'}"
            ),
            (5, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

        return annotated, self.pose_count


    def process_crowd(
        self,
        annotated,
        people_count,
        track_ids,
    ):
        self.crowd_detected = people_count > CROWD_THRESHOLD

        if self.crowd_detected:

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
        if self.fire_smoke_model is None:
            self.fire_detected = False
            self.smoke_detected = False
            self.fire_streak = 0
            self.smoke_streak = 0
            cv2.putText(
                annotated,
                "FIRE/SMOKE MODEL MISSING",
                (5, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (0, 165, 255),
                1,
                cv2.LINE_AA,
            )
            return

        results = self.fire_smoke_model(
            frame,
            conf=min(FIRE_CONFIDENCE, SMOKE_CONFIDENCE),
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

                if class_name == "fire" and confidence < FIRE_CONFIDENCE:
                    continue

                if class_name == "smoke" and confidence < SMOKE_CONFIDENCE:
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

                # Clean fire/smoke box
                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color,
                    1,
                )

                # Compact label
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(12, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.28,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        self.fire_detected = bool(current_fire)
        self.smoke_detected = bool(current_smoke)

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
            >= 5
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
            >= 5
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
# Save Fire/Smoke status for the dashboard
        status_data = {
            "fire": bool(current_fire),
            "smoke": bool(current_smoke),
            "fire_confidence": (
                round(max(current_fire) * 100, 2)
                if current_fire else 0
            ),
            "smoke_confidence": (
                round(max(current_smoke) * 100, 2)
                if current_smoke else 0
            ),
        }

        import os
        status_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "alerts",
            "live_status.json",
        )

        try:
            existing_status = {}

            if os.path.exists(status_path):
                with open(status_path, "r", encoding="utf-8") as file:
                    loaded = json.load(file)

                if isinstance(loaded, dict):
                    existing_status = loaded

            existing_status.update(status_data)

            temp_path = status_path + ".fire_tmp"
            with open(temp_path, "w", encoding="utf-8") as file:
                json.dump(existing_status, file)

            os.replace(temp_path, status_path)

        except Exception as error:
            print(f"Fire/Smoke status save skipped: {error}")

        cv2.putText(
            annotated,
            status,
            (5, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
            color,
            1,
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
        height, width = frame.shape[:2]

        if result.boxes is not None:
            for box in result.boxes:
                confidence = float(box.conf[0].item())

                x1, y1, x2, y2 = (
                    box.xyxy[0].int().cpu().tolist()
                )

                detections.append({
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                })

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    1,
                )

                cv2.putText(
                    annotated,
                    f"ID {confidence * 100:.0f}%",
                    (x1, max(12, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.28,
                    (255, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

        # Per-person ID-card compliance
        self.id_card_detected = False

        for person in getattr(self, "person_boxes", []):
            track_id = person.get("track_id")
            px1, py1, px2, py2 = person["bbox"]

            person_w = px2 - px1
            person_h = py2 - py1

            clear_view = (
                track_id is not None
                and person_w >= 35
                and person_h >= 90
                and px1 > 0
                and py1 > 0
                and px2 < width - 1
                and py2 < height - 1
            )

            status = "CHECK REQUIRED"

            if clear_view:
                # Approximate chest region of the person
                chest_x1 = px1 + int(person_w * 0.15)
                chest_x2 = px1 + int(person_w * 0.85)
                chest_y1 = py1 + int(person_h * 0.15)
                chest_y2 = py1 + int(person_h * 0.75)

                card_found = False
                matched_card = None

                for card in detections:
                    cx1, cy1, cx2, cy2 = card["bbox"]
                    center_x = (cx1 + cx2) // 2
                    center_y = (cy1 + cy2) // 2

                    if (
                        chest_x1 <= center_x <= chest_x2
                        and chest_y1 <= center_y <= chest_y2
                    ):
                        card_found = True
                        matched_card = card
                        break

                if card_found:
                    self.id_card_missing_streak[track_id] = 0
                    self.id_card_detected = True
                    status = "ID: PRESENT"

                    self.raise_event(
                        event_type="ID_CARD",
                        confidence=matched_card["confidence"] * 100,
                        severity="LOW",
                        annotated_frame=annotated,
                        track_ids=[track_id],
                        details={
                            "track_id": track_id,
                            "reason": "An ID card was detected in the estimated chest region of a tracked person.",
                            "bounding_box": matched_card["bbox"],
                        },
                    )
                else:
                    streak = (
                        self.id_card_missing_streak.get(track_id, 0) + 1
                    )
                    self.id_card_missing_streak[track_id] = streak

                    if streak >= self.id_card_missing_threshold:
                        status = "ID: MISSING"

                        if streak == self.id_card_missing_threshold:
                            self.raise_event(
                                event_type="ID_CARD_MISSING",
                                confidence=90,
                                severity="LOW",
                                annotated_frame=annotated,
                                track_ids=[track_id],
                                details={
                                    "track_id": track_id,
                                    "reason": "No ID card detected in the estimated chest region for 30 consecutive frames.",
                                    "person_bbox": [
                                        px1, py1, px2, py2
                                    ],
                                },
                            )
                    else:
                        status = "ID: CHECK REQUIRED"

            if track_id is not None:
                self.id_card_compliance[track_id] = status

            label_color = (
                (0, 255, 0) if status == "ID: PRESENT"
                else (0, 0, 255) if status == "ID: MISSING"
                else (0, 255, 255)
            )

            cv2.putText(
                annotated,
                status,
                (px1, max(15, py1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                label_color,
                1,
                cv2.LINE_AA,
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
            self.violence_label = "WARMING_UP"
            self.violence_probability = 0.0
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
        self.violence_label = label
        self.violence_probability = float(fight_probability)

        # X3D is the primary violence classifier.
        # Pose estimation remains available as supporting
        # diagnostic information, but is not mandatory.
        x3d_support = (
            fight_probability >= X3D_FIGHT_THRESHOLD
        )

        if x3d_support:
            self.violence_streak += 1
        else:
            self.violence_streak = 0

        cv2.putText(
            annotated,
            (
                f"VIOLENCE: {label} "
                f"{fight_probability * 100:.0f}%"
            ),
            (5, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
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
        # Resolution-aware clean header
        h, w = annotated.shape[:2]

        # Small top information bar
        bar_h = max(16, int(h * 0.14))

        cv2.rectangle(
            annotated,
            (0, 0),
            (w, bar_h),
            (30, 30, 30),
            -1,
        )

        font_scale = max(0.25, min(w, h) / 500.0)
        thickness = 1

        cv2.putText(
            annotated,
            "CampusSafetyAI",
            (5, max(12, int(h * 0.08))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        people_text = f"People: {people_count}"

        text_size = cv2.getTextSize(
            people_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
        )[0]

        cv2.putText(
            annotated,
            people_text,
            (
                max(5, w - text_size[0] - 5),
                max(12, int(h * 0.08)),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        # Small bottom frame counter
        frame_text = f"Frame {self.frame_count}"

        cv2.putText(
            annotated,
            frame_text,
            (5, h - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.22, font_scale * 0.8),
            (220, 220, 220),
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

                # ------------------------------------------------
                # USER-DEFINED RESTRICTED AREA
                # ------------------------------------------------
                if self.restricted_rect is None:
                    roi = cv2.selectROI(
                        "Select Restricted Area",
                        frame,
                        fromCenter=False,
                        showCrosshair=True,
                    )

                    cv2.destroyWindow(
                        "Select Restricted Area"
                    )

                    x, y, w_roi, h_roi = roi

                    if w_roi <= 0 or h_roi <= 0:
                        raise RuntimeError(
                            "No restricted area selected."
                        )

                    self.restricted_rect = (
                        int(x),
                        int(y),
                        int(x + w_roi),
                        int(y + h_roi),
                    )

                    print(
                        "✅ Restricted area selected:",
                        self.restricted_rect,
                    )

                annotated = frame.copy()

                self.frame_buffer.append(
                    frame.copy()
                )

                # Pose estimation
                annotated, pose_count = self.process_pose(
                    frame,
                    annotated,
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
                violence_result = self.process_violence(
                    annotated
                )

                # Publish complete live telemetry for Flask dashboard.
                try:
                    import os

                    status_path = str(PROJECT_ROOT / "alerts" / "live_status.json")

                    try:
                        with open(status_path, "r", encoding="utf-8") as file:
                            live_data = json.load(file)

                        if not isinstance(live_data, dict):
                            live_data = {}

                    except (OSError, json.JSONDecodeError):
                        live_data = {}

                    elapsed_live = max(
                        time.perf_counter() - start_time,
                        0.001
                    )

                    frame_number = int(
                        getattr(self, "frame_count", 0)
                    )

                    live_data.update({
                        "people_count": int(people_count),
                        "people_in_area": int(people_in_area),
                        "processing_fps": round(
                            frame_number / elapsed_live, 2
                        ),
                        "camera_id": getattr(
                            self, "camera_id", "CAM-01"
                        ),
                        "frame_number": frame_number,
                        "last_update": time.time(),
                        "module_status": {
                            "restricted_area": bool(self.restricted_area_active),
                            "fire": bool(self.fire_detected),
                            "smoke": bool(self.smoke_detected),
                            "crowd": bool(self.crowd_detected),
                            "violence": bool(
                                self.violence_streak >= X3D_REQUIRED_STRONG_WINDOWS
                            ),
                            "id_card": bool(self.id_card_detected),
                            "fire_smoke_model_loaded": self.fire_smoke_model is not None,
                        },
                        "violence_diagnostics": {
                            "label": self.violence_label,
                            "fight_probability": round(
                                float(self.violence_probability) * 100, 2
                            ),
                            "pose_count": int(self.pose_count),
                            "pose_motion": round(float(self.pose_motion), 4),
                            "pose_support": bool(self.pose_support),
                            "strong_windows": int(self.violence_streak),
                            "required_windows": X3D_REQUIRED_STRONG_WINDOWS,
                            "threshold": X3D_FIGHT_THRESHOLD,
                            "buffer_frames": len(self.frame_buffer),
                        },
                    })

                    temp_path = status_path + ".metrics_tmp"

                    with open(temp_path, "w", encoding="utf-8") as file:
                        json.dump(live_data, file)

                    os.replace(temp_path, status_path)

                except Exception as error:
                    if not getattr(self, "_status_warning_shown", False):
                        print(f"Live dashboard status update failed: {error}")
                        self._status_warning_shown = True

                self.draw_header(
                    annotated,
                    people_count,
                )
                update_live_frame(annotated)

                if writer is not None:
                    writer.write(
                        annotated
                    )

                # ------------------------------------------------
                # DISPLAY
                # ------------------------------------------------
                # Webcam mode may use an OpenCV window when a GUI
                # is available. Video-file mode is headless-safe
                # and only writes the annotated output video.
                show_live = (
                    isinstance(self.source, int)
                    or (
                        isinstance(self.source, str)
                        and self.source.startswith(("udp://", "rtsp://"))
                    )
                )

                if show_live:
                    cv2.imshow(
                        "CampusSafetyAI - Live Core Engine",
                        annotated,
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key in (
                        ord("q"),
                        27,
                    ):
                        break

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


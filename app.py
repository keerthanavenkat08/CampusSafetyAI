"""CampusSafetyAI Flask dashboard.

This backend and the Windows AI engine share the same project/alerts folder.
Run the Flask server against this file from WSL using the WSL venv if desired;
do not run a second stale copy from ~/CampusSafetyAI.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path, PureWindowsPath
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename


PROJECT_ROOT = Path(__file__).resolve().parent


def load_project_env() -> None:
    """Load local KEY=VALUE settings without overriding shell environment."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if value.startswith(("'", '"')) and value.endswith(("'", '"')):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
    except OSError as error:
        print(f"Could not read project .env file: {error}")


load_project_env()

ALERTS_DIR = PROJECT_ROOT / "alerts"
INCIDENT_DIR = ALERTS_DIR / "incidents"
EVIDENCE_DIR = ALERTS_DIR / "evidence"
NOTIFICATIONS_DIR = ALERTS_DIR / "notifications"
LIVE_FRAME_PATH = ALERTS_DIR / "live_frame.jpg"
LIVE_STATUS_PATH = ALERTS_DIR / "live_status.json"
PEOPLE_COUNT_PATH = ALERTS_DIR / "people_count.txt"

for directory in (INCIDENT_DIR, EVIDENCE_DIR, NOTIFICATIONS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

# Demo-only credentials. Set SECURITY_DASHBOARD_PASSWORD and
# ADMIN_DASHBOARD_PASSWORD in the environment before deployment.
USERS = {
    "security": {
        "password": os.getenv("SECURITY_DASHBOARD_PASSWORD", "security123"),
        "role": "security",
    },
    "admin": {
        "password": os.getenv("ADMIN_DASHBOARD_PASSWORD", "admin123"),
        "role": "admin",
    },
}

DETECTOR_DEFINITIONS = (
    ("🚧", "Restricted Area", {"RESTRICTED_AREA"}),
    ("🔥", "Fire", {"FIRE"}),
    ("💨", "Smoke", {"SMOKE"}),
    ("🥊", "Violence", {"VIOLENCE"}),
    ("👥", "Crowd", {"CROWD", "CROWD_ANOMALY"}),
    ("🪪", "ID Card", {"ID_CARD"}),
)


def update_live_frame(frame: Any) -> None:
    """Write a complete JPEG atomically so the MJPEG reader never sees a partial file."""
    import cv2

    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("OpenCV could not encode the live dashboard frame.")
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = LIVE_FRAME_PATH.with_name(
        f"{LIVE_FRAME_PATH.stem}.{os.getpid()}.tmp.jpg"
    )
    temp_path.write_bytes(encoded.tobytes())
    os.replace(temp_path, LIVE_FRAME_PATH)


def is_logged_in() -> bool:
    return "username" in session and session.get("role") in {"security", "admin"}


def _require_login_for_api():
    if not is_logged_in():
        abort(401)


def load_incidents() -> list[dict[str, Any]]:
    INCIDENT_DIR.mkdir(parents=True, exist_ok=True)
    incidents: list[dict[str, Any]] = []

    for file_path in INCIDENT_DIR.glob("INC-*.json"):
        try:
            with file_path.open("r", encoding="utf-8") as file:
                incident = json.load(file)
            if not isinstance(incident, dict):
                continue
            evidence = incident.get("evidence") or {}
            raw_evidence_path = str(evidence.get("path") or "")
            # Evidence paths may have been written by Windows or WSL.
            normalised = raw_evidence_path.replace("\\", "/")
            evidence_name = Path(normalised).name or PureWindowsPath(raw_evidence_path).name
            incident["_evidence_filename"] = secure_filename(evidence_name) or None
            incidents.append(incident)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            print(f"Could not read incident {file_path.name}: {error}")

    incidents.sort(
        key=lambda item: str(item.get("context", {}).get("timestamp", "")),
        reverse=True,
    )
    return incidents


def read_live_status() -> dict[str, Any]:
    try:
        with LIVE_STATUS_PATH.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError, TypeError):
        return {}


def read_camera_state(live_status: dict[str, Any] | None = None) -> dict[str, Any]:
    status = live_status if live_status is not None else read_live_status()
    last_update = status.get("last_update", 0)
    try:
        update_time = float(last_update)
    except (TypeError, ValueError):
        update_time = 0.0
    age_seconds = max(0.0, time.time() - update_time) if update_time else None
    # A live status update is emitted every processed camera frame.
    camera_online = age_seconds is not None and age_seconds <= 6.0
    return {
        "camera_online": camera_online,
        "age_seconds": round(age_seconds, 2) if age_seconds is not None else None,
    }


def load_notification_logs() -> list[dict[str, Any]]:
    NOTIFICATIONS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in NOTIFICATIONS_DIR.glob("notification_*.json"):
        try:
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            if isinstance(payload, dict):
                rows.append(payload)
        except (OSError, json.JSONDecodeError, TypeError):
            continue
    rows.sort(key=lambda item: str(item.get("timestamp", "")), reverse=True)
    return rows


def build_detector_cards(incidents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    active_types = {
        str(item.get("event", {}).get("type", "")).upper()
        for item in incidents
        if str(item.get("incident_status", "OPEN")).upper() == "OPEN"
    }
    return [
        {
            "icon": icon,
            "label": label,
            "active": bool(event_types & active_types),
        }
        for icon, label, event_types in DETECTOR_DEFINITIONS
    ]


def build_admin_analytics(incidents: list[dict[str, Any]]) -> dict[str, Any]:
    severity_counts = Counter(
        str(item.get("event", {}).get("severity", "MEDIUM")).upper()
        for item in incidents
    )
    for severity in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
        severity_counts.setdefault(severity, 0)

    category_counts = Counter(
        str(item.get("event", {}).get("type", "UNKNOWN")).replace("_", " ")
        for item in incidents
    )
    today = date.today()
    counts_by_day: Counter = Counter()
    for incident in incidents:
        value = str(incident.get("context", {}).get("timestamp", ""))
        try:
            incident_day = datetime.strptime(value[:19], "%Y-%m-%d %H:%M:%S").date()
            counts_by_day[incident_day] += 1
        except ValueError:
            continue

    trend = []
    for offset in range(6, -1, -1):
        day = today - timedelta(days=offset)
        trend.append({"label": day.strftime("%a"), "count": counts_by_day[day]})

    return {
        "total": len(incidents),
        "critical": severity_counts["CRITICAL"],
        "open": sum(
            1 for item in incidents
            if str(item.get("incident_status", "OPEN")).upper() == "OPEN"
        ),
        "resolved": sum(
            1 for item in incidents
            if str(item.get("incident_status", "")).upper() in {"RESOLVED", "CLOSED"}
        ),
        "category_counts": [
            {"name": name, "count": count}
            for name, count in category_counts.most_common()
        ],
        "severity_counts": dict(severity_counts),
        "trend": trend,
        "max_trend_count": max((item["count"] for item in trend), default=0),
    }


def build_notification_summary(logs: list[dict[str, Any]]) -> dict[str, int]:
    summary = {"SENT": 0, "FAILED": 0, "PENDING": 0, "OTHER": 0}
    if not logs:
        # Use incident status as a fallback if no log has been written yet.
        for incident_path in INCIDENT_DIR.glob("INC-*.json"):
            try:
                incident = json.loads(incident_path.read_text(encoding="utf-8"))
                notification = incident.get("notification", {})
                for role in ("security", "admin"):
                    status = str(notification.get(role, {}).get("status", "OTHER")).upper()
                    _count_notification_status(summary, status)
            except (OSError, json.JSONDecodeError, TypeError):
                continue
        return summary

    for log in logs:
        for role in ("security", "admin"):
            status = str(log.get(role, {}).get("status", "OTHER")).upper()
            _count_notification_status(summary, status)
    return summary


def _count_notification_status(summary: dict[str, int], status: str) -> None:
    if status == "SENT":
        summary["SENT"] += 1
    elif status == "PENDING":
        summary["PENDING"] += 1
    elif status.startswith("FAILED") or "NOT_CONFIGURED" in status:
        summary["FAILED"] += 1
    else:
        summary["OTHER"] += 1


def dashboard_state() -> dict[str, Any]:
    incidents = load_incidents()
    status = read_live_status()
    camera = read_camera_state(status)
    latest = incidents[0] if incidents else {}
    notification = latest.get("notification", {}) if latest else {}
    signature = "|".join(
        (
            str(latest.get("incident_id", "")),
            str(notification.get("security", {}).get("status", "")),
            str(notification.get("admin", {}).get("status", "")),
        )
    )
    return {
        "latest_incident_id": latest.get("incident_id", ""),
        "notification_signature": signature,
        "incident_count": len(incidents),
        "open_count": sum(
            1 for item in incidents
            if str(item.get("incident_status", "OPEN")).upper() == "OPEN"
        ),
        "people_count": status.get("people_count", 0),
        "people_in_area": status.get("people_in_area", 0),
        "processing_fps": status.get("processing_fps", 0),
        "camera_id": status.get("camera_id", "CAM-01"),
        "camera_online": camera["camera_online"],
        "last_update": status.get("last_update", 0),
        "module_status": status.get("module_status", {}),
        "violence_diagnostics": status.get("violence_diagnostics", {}),
        "detector_cards": build_detector_cards(incidents),
    }


@app.route("/")
def index():
    if not is_logged_in():
        return redirect(url_for("login"))
    return redirect(url_for("admin_dashboard" if session["role"] == "admin" else "security_dashboard"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = USERS.get(username)
        if user and secrets.compare_digest(str(user["password"]), password):
            session.clear()
            session["username"] = username
            session["role"] = user["role"]
            return redirect(url_for("index"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    if not is_logged_in():
        return redirect(url_for("login"))
    if session["role"] == "admin":
        return redirect(url_for("admin_dashboard"))
    return render_template("dashboard.html")


@app.route("/security")
def security_dashboard():
    if not is_logged_in():
        return redirect(url_for("login"))
    if session["role"] != "security":
        return redirect(url_for("admin_dashboard"))

    incidents = load_incidents()
    open_incidents = [
        item for item in incidents
        if str(item.get("incident_status", "OPEN")).upper() == "OPEN"
    ]
    live_status = read_live_status()
    camera = read_camera_state(live_status)

    try:
        people_count_file = int(PEOPLE_COUNT_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        people_count_file = 0

    latest = incidents[0] if incidents else {}
    notification = latest.get("notification", {}) if latest else {}
    notification_signature = "|".join(
        (
            str(latest.get("incident_id", "")),
            str(notification.get("security", {}).get("status", "")),
            str(notification.get("admin", {}).get("status", "")),
        )
    )

    return render_template(
        "security_dashboard.html",
        incidents=incidents,
        recent_incidents=incidents[:7],
        open_incidents=open_incidents,
        username=session["username"],
        live_status=live_status,
        people_count=live_status.get("people_count", people_count_file),
        people_in_area=live_status.get("people_in_area", 0),
        processing_fps=live_status.get("processing_fps", 0),
        camera_id=live_status.get("camera_id", "CAM-01"),
        camera_online=camera["camera_online"],
        detector_cards=build_detector_cards(incidents),
        notification_signature=notification_signature,
    )


@app.route("/admin")
def admin_dashboard():
    if not is_logged_in():
        return redirect(url_for("login"))
    if session["role"] != "admin":
        return redirect(url_for("security_dashboard"))

    incidents = load_incidents()
    status = read_live_status()
    camera = read_camera_state(status)
    logs = load_notification_logs()
    return render_template(
        "admin_dashboard.html",
        incidents=incidents,
        username=session["username"],
        analytics=build_admin_analytics(incidents),
        notification_logs=logs,
        notification_summary=build_notification_summary(logs),
        camera_online=camera["camera_online"],
        camera_id=status.get("camera_id", "CAM-01"),
        processing_fps=status.get("processing_fps", 0),
        module_status=status.get("module_status", {}),
        now_label=datetime.now().strftime("%d %b %Y, %I:%M %p"),
    )


@app.route("/evidence/<path:filename>")
def evidence(filename: str):
    if not is_logged_in():
        return redirect(url_for("login"))
    safe_name = secure_filename(Path(filename).name)
    if not safe_name:
        abort(404)
    file_path = EVIDENCE_DIR / safe_name
    if not file_path.is_file():
        abort(404)
    return send_from_directory(EVIDENCE_DIR, safe_name, as_attachment=False)


def generate_live_stream():
    while True:
        try:
            if LIVE_FRAME_PATH.is_file():
                frame_bytes = LIVE_FRAME_PATH.read_bytes()
                if frame_bytes:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Cache-Control: no-cache\r\n\r\n"
                        + frame_bytes
                        + b"\r\n"
                    )
        except OSError:
            pass
        time.sleep(0.05)


@app.route("/video_feed")
def video_feed():
    if not is_logged_in():
        return redirect(url_for("login"))
    return Response(
        generate_live_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.route("/api/status")
def api_status():
    _require_login_for_api()
    payload = read_live_status()
    payload.update(read_camera_state(payload))
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/incidents")
def api_incidents():
    _require_login_for_api()
    response = jsonify(load_incidents()[:100])
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/incidents/<incident_id>")
def api_incident(incident_id: str):
    _require_login_for_api()
    for incident in load_incidents():
        if incident.get("incident_id") == incident_id:
            response = jsonify(incident)
            response.headers["Cache-Control"] = "no-store"
            return response
    abort(404)


@app.route("/api/dashboard-state")
def api_dashboard_state():
    _require_login_for_api()
    response = jsonify(dashboard_state())
    response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    print("CampusSafetyAI dashboard")
    print("Security login: security / security123 (demo default)")
    print("Admin login: admin / admin123 (demo default)")
    debug_enabled = os.getenv("FLASK_DEBUG", "0").strip() == "1"
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=debug_enabled)

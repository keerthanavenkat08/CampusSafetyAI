"""Gmail notification service for CampusSafetyAI.

Configuration is read from process environment variables first, then from a
project-local .env file. Keep .env private; never commit or upload it.
"""

from __future__ import annotations

import argparse
import json
import os
import smtplib
import ssl
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
ALERTS_DIR = PROJECT_ROOT / "alerts"
NOTIFICATION_LOG_DIR = ALERTS_DIR / "notifications"
NOTIFICATION_LOG_DIR.mkdir(parents=True, exist_ok=True)


def _load_dotenv_file() -> None:
    """Load simple KEY=VALUE entries without overriding real environment vars."""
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
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError as error:
        print(f"Could not read .env configuration: {error}")


def get_email_config() -> dict[str, Any]:
    _load_dotenv_file()
    try:
        port = int(os.getenv("SMTP_PORT", "587").strip())
    except ValueError:
        port = 587
    return {
        "smtp_host": os.getenv("SMTP_HOST", "smtp.gmail.com").strip(),
        "smtp_port": port,
        "smtp_username": os.getenv("SMTP_USERNAME", "").strip(),
        "smtp_password": os.getenv("SMTP_PASSWORD", "").replace(" ", "").strip(),
        "security_email": os.getenv("SECURITY_EMAIL", "").strip(),
        "admin_email": os.getenv("ADMIN_EMAIL", "").strip(),
    }


def _incident_value(incident: dict, section: str, key: str, default: str = "Not recorded") -> str:
    return str(incident.get(section, {}).get(key, default))


def build_email(recipient: str, role: str, incident: dict, sender: str) -> EmailMessage:
    event = incident.get("event", {})
    explanation = incident.get("explanation", {})
    context = incident.get("context", {})
    evidence = incident.get("evidence", {})

    event_type = str(event.get("type", "UNKNOWN"))
    severity = str(event.get("severity", "UNSPECIFIED"))
    confidence = event.get("confidence_percent", "N/A")
    subject = f"[CampusSafetyAI] {severity} - {event_type}"

    body = f"""CampusSafetyAI Safety Alert

Recipient Role: {role}

Incident ID:
{incident.get('incident_id', 'UNKNOWN')}

Event:
{event_type}

Severity:
{severity}

Confidence:
{confidence}%

What was detected:
{explanation.get('what_was_detected', event_type)}

Why was it detected:
{explanation.get('why_detected', 'No explanation was recorded.')}

Camera:
{context.get('camera_id', 'Unknown')}

Location:
{context.get('location', 'Unknown')}

Timestamp:
{context.get('timestamp', 'Unknown')}

Evidence:
{evidence.get('path', 'Not available')}

Incident Status:
{incident.get('incident_status', 'OPEN')}

Please open the CampusSafetyAI dashboard to review this incident.
"""
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)

    # Attach incident evidence image
    evidence_path = evidence.get("path")

    if evidence_path:
        image_path = Path(evidence_path)

        if image_path.is_file() and image_path.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }:
            try:
                image_data = image_path.read_bytes()
                subtype = "png" if image_path.suffix.lower() == ".png" else "jpeg"

                message.add_attachment(
                    image_data,
                    maintype="image",
                    subtype=subtype,
                    filename=image_path.name,
                )

                print(f"Evidence attached: {image_path.name}")

            except OSError as error:
                print(f"Could not attach evidence: {error}")

    return message

def send_email(recipient: str, role: str, incident: dict) -> dict[str, Any]:
    """Send one message and return an explicit success/error result."""
    config = get_email_config()
    missing = []
    for key, label in (
        ("smtp_username", "SMTP_USERNAME"),
        ("smtp_password", "SMTP_PASSWORD"),
        ("security_email" if role.upper() == "SECURITY" else "admin_email",
         "SECURITY_EMAIL" if role.upper() == "SECURITY" else "ADMIN_EMAIL"),
    ):
        if not config[key]:
            missing.append(label)

    if missing:
        reason = "Missing configuration: " + ", ".join(missing)
        print(f"{role}: {reason}")
        return {"sent": False, "error": reason}

    if not recipient:
        return {"sent": False, "error": f"No recipient configured for {role}."}

    try:
        message = build_email(
            recipient=recipient,
            role=role,
            incident=incident,
            sender=config["smtp_username"],
        )
        context = ssl.create_default_context()

        if config["smtp_port"] == 465:
            with smtplib.SMTP_SSL(
                config["smtp_host"],
                config["smtp_port"],
                timeout=20,
                context=context,
            ) as server:
                server.ehlo()
                server.login(config["smtp_username"], config["smtp_password"])
                refused = server.send_message(message)
        else:
            with smtplib.SMTP(
                config["smtp_host"],
                config["smtp_port"],
                timeout=20,
            ) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                server.login(config["smtp_username"], config["smtp_password"])
                refused = server.send_message(message)

        if refused:
            return {"sent": False, "error": f"SMTP refused recipient(s): {refused}"}

        print(f"{role} email accepted by SMTP for {recipient}.")
        return {"sent": True, "error": None}

    except (OSError, smtplib.SMTPException, ssl.SSLError, ValueError) as error:
        print(f"Could not send {role} notification: {error}")
        return {"sent": False, "error": f"{type(error).__name__}: {error}"}
    except Exception as error:  # Defensive guard; incident creation must continue.
        print(f"Unexpected {role} notification error: {error}")
        return {"sent": False, "error": f"{type(error).__name__}: {error}"}


def _atomic_json_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)
    os.replace(temp_path, path)


def save_notification_log(
    incident: dict,
    security_result: dict,
    admin_result: dict,
) -> Path:
    config = get_email_config()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_data = {
        "incident_id": incident.get("incident_id", "UNKNOWN"),
        "timestamp": timestamp,
        "security": {
            "recipient": config["security_email"],
            "status": "SENT" if security_result.get("sent") else "FAILED_OR_NOT_CONFIGURED",
            "error": security_result.get("error"),
        },
        "admin": {
            "recipient": config["admin_email"],
            "status": "SENT" if admin_result.get("sent") else "FAILED_OR_NOT_CONFIGURED",
            "error": admin_result.get("error"),
        },
    }
    filename = f"notification_{incident.get('incident_id', 'UNKNOWN')}.json"
    log_path = NOTIFICATION_LOG_DIR / filename
    _atomic_json_write(log_path, log_data)
    return log_path


def notify_security_and_admin(incident: dict) -> dict[str, Any]:
    """Attempt both deliveries independently; never suppress the incident."""
    print("\n" + "=" * 68)
    print("CAMPUS SAFETY NOTIFICATION SERVICE")
    print("=" * 68)

    config = get_email_config()
    security_result = send_email(config["security_email"], "SECURITY", incident)
    admin_result = send_email(config["admin_email"], "ADMIN", incident)

    security_status = "SENT" if security_result["sent"] else "FAILED_OR_NOT_CONFIGURED"
    admin_status = "SENT" if admin_result["sent"] else "FAILED_OR_NOT_CONFIGURED"
    log_path = save_notification_log(incident, security_result, admin_result)

    print("Security:", security_status)
    print("Admin:", admin_status)
    print("Notification log:", log_path)
    print("=" * 68)

    return {
        "security": security_status,
        "admin": admin_status,
        "security_error": security_result.get("error"),
        "admin_error": admin_result.get("error"),
        "log": str(log_path),
    }


def update_incident_status(incident_path: str | Path, result: dict[str, Any]) -> None:
    """Persist delivery status and log reference into the corresponding incident."""
    path = Path(incident_path)
    with path.open("r", encoding="utf-8") as file:
        incident = json.load(file)

    notification = incident.setdefault("notification", {})
    for role in ("security", "admin"):
        role_data = notification.setdefault(role, {})
        role_data["required"] = True
        role_data["status"] = result.get(role, "FAILED_OR_NOT_CONFIGURED")

    notification["last_attempt_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    notification["log_path"] = result.get("log")
    errors = {
        key: result.get(key)
        for key in ("security_error", "admin_error")
        if result.get(key)
    }
    if errors:
        notification["errors"] = errors
    else:
        notification.pop("errors", None)
    _atomic_json_write(path, incident)


def _send_latest_incident() -> None:
    incident_dir = ALERTS_DIR / "incidents"
    files = sorted(
        incident_dir.glob("INC-*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not files:
        print("No incident found in alerts/incidents.")
        return

    incident_path = files[0]
    with incident_path.open("r", encoding="utf-8") as file:
        incident = json.load(file)
    result = notify_security_and_admin(incident)
    update_incident_status(incident_path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CampusSafetyAI Gmail notification utility")
    parser.add_argument(
        "--send-latest",
        action="store_true",
        help="Send the newest incident to the configured Security and Admin recipients.",
    )
    args = parser.parse_args()

    config = get_email_config()
    print("Gmail configuration check (values hidden):")
    print("SMTP host configured:", bool(config["smtp_host"]))
    print("Sender configured:", bool(config["smtp_username"]))
    print("App password configured:", bool(config["smtp_password"]))
    print("Security recipient configured:", bool(config["security_email"]))
    print("Admin recipient configured:", bool(config["admin_email"]))

    if args.send_latest:
        _send_latest_incident()
    else:
        print("No email was sent. Use --send-latest only when you intentionally want to send a real message.")

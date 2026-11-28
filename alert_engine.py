import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

ALERTS_DIR = (
    PROJECT_ROOT
    / "alerts"
    / "incidents"
)

ALERTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CREATE INCIDENT
# ============================================================

def create_incident(
    explanation,
    severity="MEDIUM",
    send_notifications=True,
):
    """
    Create a unified campus safety incident.

    Flow:

        Explainable AI
              ↓
        Alert Engine
              ↓
     Security + Admin
    """

    timestamp = datetime.now()

    incident_id = (
        f"INC-{timestamp.strftime('%Y%m%d')}-"
        f"{uuid4().hex[:8].upper()}"
    )

    incident = {

        "incident_id": incident_id,

        "event": {
            "type": explanation[
                "event_type"
            ],

            "severity": severity,

            "confidence_percent":
                explanation[
                    "confidence_percent"
                ],
        },

        "explanation": {

            "what_was_detected":
                explanation[
                    "what_was_detected"
                ],

            "why_detected":
                explanation[
                    "why_detected"
                ],

            "additional_details":
                explanation[
                    "additional_details"
                ],
        },

        "context": {

            "camera_id":
                explanation[
                    "camera_id"
                ],

            "location":
                explanation[
                    "location"
                ],

            "timestamp":
                explanation[
                    "timestamp"
                ],
        },

        "evidence": {

            "path":
                explanation[
                    "evidence_path"
                ],
        },

        "people": {

            "anonymous_track_ids":
                explanation[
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

    # ========================================================
    # SAVE INITIAL INCIDENT
    # ========================================================

    filepath = (
        ALERTS_DIR
        / f"{incident_id}.json"
    )

    with open(
        filepath,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            incident,
            file,
            indent=4,
        )

    # ========================================================
    # SEND NOTIFICATIONS
    # ========================================================

    if send_notifications:

        try:

            from notification_service import (
                notify_security_and_admin
            )

            notification_result = (
                notify_security_and_admin(
                    incident
                )
            )

            incident[
                "notification"
            ][
                "security"
            ][
                "status"
            ] = notification_result[
                "security"
            ]

            incident[
                "notification"
            ][
                "admin"
            ][
                "status"
            ] = notification_result[
                "admin"
            ]

            # Save updated notification status
            with open(
                filepath,
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    incident,
                    file,
                    indent=4,
                )

        except Exception as error:

            print(
                "\n⚠️ Notification service "
                "could not be executed."
            )

            print(
                "Reason:",
                error
            )

    # ========================================================
    # DISPLAY INCIDENT
    # ========================================================

    print("\n" + "=" * 70)
    print("🚨 CAMPUS SAFETY INCIDENT CREATED")
    print("=" * 70)

    print(
        "Incident ID:",
        incident_id
    )

    print(
        "Event:",
        incident["event"]["type"]
    )

    print(
        "Severity:",
        severity
    )

    print(
        "Confidence:",
        f'{incident["event"]["confidence_percent"]:.2f}%'
    )

    print(
        "Why detected:",
        incident["explanation"][
            "why_detected"
        ]
    )

    print(
        "Camera:",
        incident["context"][
            "camera_id"
        ]
    )

    print(
        "Location:",
        incident["context"][
            "location"
        ]
    )

    print(
        "Evidence:",
        incident["evidence"]["path"]
    )

    print(
        "🛡️ Security:",
        incident["notification"][
            "security"
        ]["status"]
    )

    print(
        "👨‍💼 Admin:",
        incident["notification"][
            "admin"
        ]["status"]
    )

    print(
        "Incident saved:",
        filepath
    )

    print("=" * 70)

    return filepath


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    from explainable_ai import (
        create_explanation
    )

    explanation = create_explanation(
        event_type="VIOLENCE",
        confidence=87.23,
        camera_id="TEST-CAM-01",
        location="Test Environment",
        evidence_path=(
            "test/evidence.jpg"
        ),
        track_ids=[1, 2],
        extra_details={
            "model": "X3D-M",
            "classification": "Fight",
            "frames_used": 32,
        },
    )

    create_incident(
        explanation=explanation,
        severity="HIGH",
        send_notifications=False,
    )
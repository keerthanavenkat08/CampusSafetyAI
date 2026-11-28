from datetime import datetime


# ============================================================
# EXPLANATION ENGINE
# ============================================================

def create_explanation(
    event_type,
    confidence,
    camera_id="CAM-01",
    location="Unknown",
    evidence_path=None,
    track_ids=None,
    extra_details=None,
):
    """
    Creates a human-readable explanation for an AI event.

    The explanation is based only on information supplied
    by the detector. It does not invent causes or emotions.
    """

    event_type = event_type.upper()

    # --------------------------------------------------------
    # Event-specific explanation
    # --------------------------------------------------------

    explanations = {

        "VIOLENCE": (
            "The X3D-M violence classifier "
            "classified the observed video segment "
            "as Fight."
        ),

        "FIRE": (
            "The Fire/Smoke YOLO model detected "
            "a fire region in the observed frame."
        ),

        "SMOKE": (
            "The Fire/Smoke YOLO model detected "
            "a smoke region in the observed frame."
        ),

        "RESTRICTED_AREA": (
            "A tracked person was detected inside "
            "the configured restricted area."
        ),

        "CROWD_ANOMALY": (
            "The people count exceeded the configured "
            "crowd threshold."
        ),

        "ID_CARD": (
            "The ID-card detection model identified "
            "an ID-card region in the observed frame."
        ),
    }

    reason = explanations.get(
        event_type,
        "An AI safety event was detected."
    )

    # --------------------------------------------------------
    # Extra evidence
    # --------------------------------------------------------

    details = {}

    if extra_details:
        details.update(
            extra_details
        )

    # --------------------------------------------------------
    # Build explanation object
    # --------------------------------------------------------

    explanation = {
        "event_type": event_type,

        "what_was_detected": event_type,

        "why_detected": reason,

        "confidence_percent": round(
            float(confidence),
            2
        ),

        "camera_id": camera_id,

        "location": location,

        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "evidence_path": (
            str(evidence_path)
            if evidence_path
            else None
        ),

        "anonymous_track_ids": (
            track_ids
            if track_ids
            else []
        ),

        "additional_details": details,
    }

    return explanation


# ============================================================
# DISPLAY EXPLANATION
# ============================================================

def print_explanation(explanation):

    print("\n" + "=" * 65)
    print("🧠 EXPLAINABLE AI - EVENT EXPLANATION")
    print("=" * 65)

    print(
        "Event:",
        explanation["event_type"]
    )

    print(
        "What was detected:",
        explanation["what_was_detected"]
    )

    print(
        "Why detected:",
        explanation["why_detected"]
    )

    print(
        "Confidence:",
        f'{explanation["confidence_percent"]:.2f}%'
    )

    print(
        "Camera:",
        explanation["camera_id"]
    )

    print(
        "Location:",
        explanation["location"]
    )

    print(
        "Time:",
        explanation["timestamp"]
    )

    print(
        "Evidence:",
        explanation["evidence_path"]
    )

    print(
        "Anonymous track IDs:",
        explanation["anonymous_track_ids"]
    )

    if explanation["additional_details"]:

        print(
            "Additional details:",
            explanation["additional_details"]
        )

    print("=" * 65)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    explanation = create_explanation(
        event_type="VIOLENCE",
        confidence=87.23,
        camera_id="CAM-01",
        location="Block A - Ground Floor",
        evidence_path=(
            "alerts/violence/evidence_001.jpg"
        ),
        track_ids=[3, 7],
        extra_details={
            "model": "X3D-M",
            "classification": "Fight",
            "frames_used": 32,
        },
    )

    print_explanation(
        explanation
    )
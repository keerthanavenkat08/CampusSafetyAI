from pathlib import Path

from src.violence_detection import ViolenceDetector
from test_video_violence import load_video

from explainable_ai import (
    create_explanation,
    print_explanation,
)

from alert_engine import create_incident


# ============================================================
# REAL RWF-2000 FIGHT TEST
# ============================================================

VIDEO_PATH = Path(
    "data/RWF-2000/RWF-2000/val/Fight/"
    "0Ow4cotKOuw_2.avi"
)


def main():

    print("\n" + "=" * 70)
    print("REAL VIOLENCE → EXPLAINABLE AI → ALERT TEST")
    print("=" * 70)

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Fight video not found:\n{VIDEO_PATH}"
        )

    # --------------------------------------------------------
    # Load X3D
    # --------------------------------------------------------

    detector = ViolenceDetector()

    print("\nActual Fight video:")
    print(VIDEO_PATH)

    # --------------------------------------------------------
    # Prepare actual video
    # --------------------------------------------------------

    video_tensor = load_video(
        str(VIDEO_PATH),
        detector.num_frames,
        detector.frame_size,
    )

    print(
        "\nInput shape:",
        tuple(video_tensor.shape)
    )

    # --------------------------------------------------------
    # REAL X3D PREDICTION
    # --------------------------------------------------------

    label, confidence = detector.predict(
        video_tensor
    )

    confidence_percent = (
        confidence * 100
    )

    print("\n" + "-" * 60)
    print("REAL X3D RESULT")
    print("-" * 60)

    print(
        "Prediction:",
        label
    )

    print(
        "Confidence:",
        f"{confidence_percent:.2f}%"
    )

    # --------------------------------------------------------
    # Only create a violence incident when
    # the actual model predicts Fight.
    # --------------------------------------------------------

    if label != "Fight":

        print(
            "\n✅ Model did not classify this video as Fight."
        )

        print(
            "No violence incident created."
        )

        return

    # --------------------------------------------------------
    # EXPLAINABLE AI
    # --------------------------------------------------------

    explanation = create_explanation(
        event_type="VIOLENCE",
        confidence=confidence_percent,
        camera_id="TEST-CAM-01",
        location="RWF-2000 Test Environment",
        evidence_path=str(
            VIDEO_PATH
        ),
        track_ids=[],
        extra_details={
            "model": "X3D-M",
            "classification": label,
            "frames_used": detector.num_frames,
            "frame_size": detector.frame_size,
        },
    )

    print_explanation(
        explanation
    )

    # --------------------------------------------------------
    # ALERT ENGINE
    # --------------------------------------------------------

    incident_path = create_incident(
        explanation=explanation,
        severity="HIGH",
    )

    print(
        "\n✅ Real violence event processed:"
    )

    print(
        incident_path
    )


if __name__ == "__main__":
    main()
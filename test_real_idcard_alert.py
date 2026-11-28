from pathlib import Path
import cv2

from src.id_card_detection import IDCardDetector
from explainable_ai import create_explanation, print_explanation
from alert_engine import create_incident


TEST_DIR = Path(
    "data/id_card_single_class/test/images"
)


def main():

    images = sorted(
        TEST_DIR.glob("*.jpg")
    )

    if not images:
        raise RuntimeError(
            f"No test images found in {TEST_DIR}"
        )

    image_path = images[0]

    print("\nActual test image:")
    print(image_path)

    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise RuntimeError(
            "Could not read test image."
        )

    detector = IDCardDetector()

    detections = detector.detect(
        image
    )

    if not detections:

        print(
            "\nNo ID-card detected."
        )

        return

    # Use the first REAL detection
    detection = detections[0]

    confidence = (
        detection["confidence"] * 100
    )

    bbox = detection["bbox"]

    # --------------------------------------------------------
    # REAL EXPLANATION
    # --------------------------------------------------------

    explanation = create_explanation(
        event_type="ID_CARD",
        confidence=confidence,
        camera_id="TEST-CAM-01",
        location="Test Environment",
        evidence_path=str(
            image_path
        ),
        track_ids=[],
        extra_details={
            "model": "YOLO11n-ID-card",
            "bounding_box": bbox,
            "class": detection["class"],
        },
    )

    print_explanation(
        explanation
    )

    # --------------------------------------------------------
    # REAL ALERT ENGINE EVENT
    # --------------------------------------------------------

    create_incident(
        explanation=explanation,
        severity="MEDIUM",
    )


if __name__ == "__main__":
    main()

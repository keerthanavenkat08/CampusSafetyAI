from pathlib import Path
import cv2

from ultralytics import YOLO

from explainable_ai import create_explanation, print_explanation
from alert_engine import create_incident


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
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

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "fire_smoke_test_images"
)

# Actual dataset location
ACTUAL_TEST_DIR = Path(
    "/mnt/c/Users/keerthana/Downloads/"
    "fire_and_smoke_final.v1i.yolov11/"
    "test/images"
)

CONFIDENCE = 0.25


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("REAL FIRE/SMOKE → EXPLAINABLE AI → ALERT TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    # --------------------------------------------------------
    # Find actual test images
    # --------------------------------------------------------

    images = sorted(
        ACTUAL_TEST_DIR.glob("*.jpg")
    )

    if not images:

        images = sorted(
            ACTUAL_TEST_DIR.glob("*.jpeg")
        )

    if not images:

        images = sorted(
            ACTUAL_TEST_DIR.glob("*.png")
        )

    if not images:
        raise RuntimeError(
            f"No test images found:\n{ACTUAL_TEST_DIR}"
        )

    # --------------------------------------------------------
    # Use first test image with a prediction
    # --------------------------------------------------------

    model = YOLO(
        str(MODEL_PATH)
    )

    print("\nModel loaded ✅")
    print(
        "Classes:",
        model.names
    )

    selected_image = None
    selected_detection = None

    print("\nSearching test images...")

    for image_path in images:

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            continue

        results = model(
            image,
            conf=CONFIDENCE,
            verbose=False
        )

        result = results[0]

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(
                box.cls[0].item()
            )

            confidence = float(
                box.conf[0].item()
            )

            class_name = (
                model.names[class_id]
            )

            if class_name in (
                "fire",
                "smoke"
            ):

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .int()
                    .cpu()
                    .tolist()
                )

                selected_image = image_path

                selected_detection = {
                    "class": class_name,
                    "confidence": confidence,
                    "bbox": [
                        x1,
                        y1,
                        x2,
                        y2
                    ]
                }

                break

        if selected_detection:
            break

    if selected_detection is None:

        print(
            "\nNo fire/smoke prediction "
            "found in the test images."
        )

        return

    # --------------------------------------------------------
    # REAL MODEL OUTPUT
    # --------------------------------------------------------

    event_type = (
        selected_detection["class"]
        .upper()
    )

    confidence = (
        selected_detection["confidence"]
        * 100
    )

    bbox = selected_detection["bbox"]

    print("\nREAL MODEL DETECTION")
    print("-----------------------------")
    print(
        "Image:",
        selected_image
    )
    print(
        "Class:",
        event_type
    )
    print(
        "Confidence:",
        f"{confidence:.2f}%"
    )
    print(
        "Bounding box:",
        bbox
    )

    # --------------------------------------------------------
    # EXPLAINABLE AI
    # --------------------------------------------------------

    explanation = create_explanation(
        event_type=event_type,
        confidence=confidence,
        camera_id="TEST-CAM-01",
        location="Fire/Smoke Test Environment",
        evidence_path=str(
            selected_image
        ),
        track_ids=[],
        extra_details={
            "model": "YOLO11n-SmokeFire",
            "detected_class": selected_detection[
                "class"
            ],
            "bounding_box": bbox,
        },
    )

    print_explanation(
        explanation
    )

    # --------------------------------------------------------
    # ALERT ENGINE
    # --------------------------------------------------------

    severity = "HIGH"

    create_incident(
        explanation=explanation,
        severity=severity
    )


if __name__ == "__main__":
    main()
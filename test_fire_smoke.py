from pathlib import Path
from ultralytics import YOLO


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

TEST_IMAGES = Path(
    "/mnt/c/Users/keerthana/Downloads/"
    "fire_and_smoke_final.v1i.yolov11/"
    "test/images"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "fire_smoke_test"
)


# ============================================================
# SETTINGS
# ============================================================

CONFIDENCE = 0.25


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("CampusSafetyAI - Fire/Smoke Test")
    print("=" * 70)

    # --------------------------------------------------------
    # CHECK PATHS
    # --------------------------------------------------------

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    if not TEST_IMAGES.is_dir():
        raise FileNotFoundError(
            f"Test image folder not found:\n{TEST_IMAGES}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print("\nLoading Fire/Smoke model...")

    model = YOLO(
        str(MODEL_PATH)
    )

    print("✅ Model loaded")

    print(
        "Classes:",
        model.names
    )

    # --------------------------------------------------------
    # TEST IMAGE COUNT
    # --------------------------------------------------------

    images = []

    for extension in (
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.JPG",
        "*.JPEG",
        "*.PNG",
    ):
        images.extend(
            TEST_IMAGES.glob(extension)
        )

    images = sorted(
        set(images)
    )

    print(
        "\nTest images:",
        len(images)
    )

    if not images:
        raise RuntimeError(
            "No test images found."
        )

    # --------------------------------------------------------
    # RUN PREDICTION
    # --------------------------------------------------------

    print("\nRunning predictions...\n")

    results = model.predict(
        source=str(TEST_IMAGES),
        conf=CONFIDENCE,
        save=True,
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
        verbose=False
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    fire_images = 0
    smoke_images = 0
    fire_boxes = 0
    smoke_boxes = 0

    for result in results:

        image_has_fire = False
        image_has_smoke = False

        if result.boxes is not None:

            for cls in result.boxes.cls:

                class_id = int(
                    cls.item()
                )

                class_name = (
                    model.names[class_id]
                )

                if class_name == "fire":
                    fire_boxes += 1
                    image_has_fire = True

                elif class_name == "smoke":
                    smoke_boxes += 1
                    image_has_smoke = True

        if image_has_fire:
            fire_images += 1

        if image_has_smoke:
            smoke_images += 1

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FIRE/SMOKE TEST COMPLETE")
    print("=" * 70)

    print(
        "Images tested:",
        len(images)
    )

    print(
        "Images containing predicted fire:",
        fire_images
    )

    print(
        "Images containing predicted smoke:",
        smoke_images
    )

    print(
        "Total fire boxes:",
        fire_boxes
    )

    print(
        "Total smoke boxes:",
        smoke_boxes
    )

    print(
        "Prediction output:",
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main() 
from pathlib import Path
import shutil


SOURCE = Path("data/id_card")
DEST = Path("data/id_card_single_class")

ID_CARD_CLASS_ID = 3

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG",
}


def convert_polygon_to_box(coords):
    """
    Convert normalized polygon coordinates:

        x1 y1 x2 y2 x3 y3 ...

    into normalized YOLO bounding box:

        center_x center_y width height
    """

    xs = [
        float(coords[i])
        for i in range(0, len(coords), 2)
    ]

    ys = [
        float(coords[i])
        for i in range(1, len(coords), 2)
    ]

    min_x = min(xs)
    max_x = max(xs)

    min_y = min(ys)
    max_y = max(ys)

    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2

    width = max_x - min_x
    height = max_y - min_y

    return (
        center_x,
        center_y,
        width,
        height,
    )


def process_split(split):

    source_images = (
        SOURCE / split / "images"
    )

    source_labels = (
        SOURCE / split / "labels"
    )

    dest_images = (
        DEST / split / "images"
    )

    dest_labels = (
        DEST / split / "labels"
    )

    dest_images.mkdir(
        parents=True,
        exist_ok=True
    )

    dest_labels.mkdir(
        parents=True,
        exist_ok=True
    )

    image_count = 0
    id_card_images = 0
    id_card_annotations = 0
    box_annotations = 0
    polygon_annotations = 0

    for image_path in sorted(
        source_images.iterdir()
    ):

        if image_path.suffix not in IMAGE_EXTENSIONS:
            continue

        image_count += 1

        label_files = list(
            source_labels.glob(
                f"{image_path.stem}*.txt"
            )
        )

        new_annotations = []

        # --------------------------------------------------
        # Read all candidate label files
        # --------------------------------------------------

        for label_path in label_files:

            try:

                lines = label_path.read_text(
                    encoding="utf-8"
                ).splitlines()

            except Exception:
                continue

            for line in lines:

                parts = line.strip().split()

                if len(parts) < 5:
                    continue

                try:
                    class_id = int(parts[0])
                except ValueError:
                    continue

                # Keep ONLY class 3 = ID-card
                if class_id != ID_CARD_CLASS_ID:
                    continue

                coords = parts[1:]

                # ------------------------------------------
                # Normal YOLO bounding box
                # ------------------------------------------

                if len(coords) == 4:

                    try:
                        x, y, w, h = map(
                            float,
                            coords
                        )
                    except ValueError:
                        continue

                    new_annotations.append(
                        f"0 {x:.6f} {y:.6f} "
                        f"{w:.6f} {h:.6f}"
                    )

                    box_annotations += 1

                # ------------------------------------------
                # Polygon / segmentation
                # ------------------------------------------

                elif (
                    len(coords) >= 6
                    and len(coords) % 2 == 0
                ):

                    try:
                        (
                            x,
                            y,
                            w,
                            h,
                        ) = convert_polygon_to_box(
                            coords
                        )

                    except ValueError:
                        continue

                    new_annotations.append(
                        f"0 {x:.6f} {y:.6f} "
                        f"{w:.6f} {h:.6f}"
                    )

                    polygon_annotations += 1

        # --------------------------------------------------
        # Copy image
        # --------------------------------------------------

        shutil.copy2(
            image_path,
            dest_images / image_path.name
        )

        # --------------------------------------------------
        # Save converted labels
        # --------------------------------------------------

        output_label = (
            dest_labels
            / f"{image_path.stem}.txt"
        )

        output_label.write_text(
            "\n".join(new_annotations)
            + ("\n" if new_annotations else ""),
            encoding="utf-8"
        )

        if new_annotations:
            id_card_images += 1
            id_card_annotations += len(
                new_annotations
            )

    print(
        f"\n{split.upper()}"
    )

    print(
        f"Images copied: {image_count}"
    )

    print(
        f"Images with ID-card: "
        f"{id_card_images}"
    )

    print(
        f"ID-card annotations: "
        f"{id_card_annotations}"
    )

    print(
        f"  Normal boxes: "
        f"{box_annotations}"
    )

    print(
        f"  Polygons converted: "
        f"{polygon_annotations}"
    )


def create_yaml():

    yaml_content = """train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names: ['ID-card']
"""

    yaml_path = DEST / "data.yaml"

    yaml_path.write_text(
        yaml_content,
        encoding="utf-8"
    )

    print(
        f"\nCreated: {yaml_path}"
    )


def main():

    print("=" * 60)
    print("ID-CARD DATASET CONVERSION")
    print("=" * 60)

    for split in (
        "train",
        "valid",
        "test",
    ):
        process_split(split)

    create_yaml()

    print("\n✅ Conversion complete")


if __name__ == "__main__":
    main()

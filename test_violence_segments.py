import cv2
import numpy as np
from campus_safety_demo1 import X3DViolenceModel, X3D_CHECKPOINT_PATH

video = r"C:\CampusSafetyAI_repaired\WhatsApp Video 2026-11-18 at 12.02.55 AM.mp4"

segments = [
    ("Segment 1", 8, 13),
    ("Segment 2", 13, 23),
    ("Segment 3", 33, 36),
    ("Segment 4", 89, 93),
    ("Segment 5", 233, 245),
]

cap = cv2.VideoCapture(video)

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)
print("Video FPS:", fps)

print("\nLoading X3D-M model...")
model = X3DViolenceModel(X3D_CHECKPOINT_PATH)

for name, start, end in segments:
    frames = []
    frame_numbers = np.linspace(
        int(start * fps),
        int(end * fps),
        32
    ).astype(int)

    for frame_number in frame_numbers:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        success, frame = cap.read()
        if success:
            frames.append(frame)

    print(f"\n{name}: {start}s to {end}s")
    print("Frames collected:", len(frames))

    if len(frames) < 16:
        print("Not enough frames. Skipping.")
        continue

    label, confidence, fight_probability = model.predict(frames)

    print("Prediction:", label)
    print("Confidence:", round(confidence * 100, 2), "%")
    print("Fight probability:", round(fight_probability * 100, 2), "%")

cap.release()
print("\nSegment testing completed.")

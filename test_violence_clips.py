import cv2
from pathlib import Path

from campus_safety_demo1 import (
    X3DViolenceModel,
    X3D_CHECKPOINT_PATH,
    X3D_FIGHT_THRESHOLD,
)

CLIP_DIR = Path("running_test_clips")

print("=" * 60)
print("CAMPUS SAFETY AI - DIRECT X3D VIOLENCE TEST")
print("=" * 60)

model = X3DViolenceModel(X3D_CHECKPOINT_PATH)

clips = sorted(CLIP_DIR.glob("*.mp4"))

if not clips:
    print("ERROR: No video clips found!")
    raise SystemExit(1)

for clip in clips:
    print("\n" + "-" * 50)
    print("Testing:", clip.name)

    cap = cv2.VideoCapture(str(clip))
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()

    if not frames:
        print("ERROR: Could not read video.")
        continue

    label, confidence, fight_probability = model.predict(frames)

    print("Frames:", len(frames))
    print("Prediction:", label)
    print(f"Fight probability: {fight_probability * 100:.2f}%")
    print(f"Alert threshold: {X3D_FIGHT_THRESHOLD * 100:.0f}%")

    if fight_probability >= X3D_FIGHT_THRESHOLD:
        print("RESULT: STRONG FIGHT PREDICTION")
    else:
        print("RESULT: BELOW ALERT THRESHOLD")

print("\n" + "=" * 60)
print("ALL CLIPS TESTED")
print("=" * 60)

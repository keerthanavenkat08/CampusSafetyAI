"""Lightweight CampusSafetyAI project self-check.

This script does not load the heavy AI models, open a camera, or send email.
It checks Python syntax, required project files, model-weight availability,
and whether the local notification configuration is present.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REQUIRED_FILES = (
    ROOT / "campus_safety_demo1.py",
    ROOT / "notification_service.py",
    ROOT / "app.py",
    ROOT / "templates" / "security_dashboard.html",
    ROOT / "templates" / "admin_dashboard.html",
    ROOT / "templates" / "login.html",
)

REQUIRED_MODELS = {
    "Person YOLO": (ROOT / "src" / "yolo11n.pt",),
    "Pose YOLO": (ROOT / "yolo11n-pose.pt",),
    "X3D violence": (ROOT / "models" / "x3d_m_rwf2000_best.pth",),
    "ID card YOLO": (
        ROOT / "runs" / "detect" / "runs" / "detect" / "id_card_yolo11n" / "weights" / "best.pt",
        ROOT / "runs" / "detect" / "id_card_yolo11n" / "weights" / "best.pt",
    ),
}

FIRE_MODELS = (
    ROOT / "runs" / "detect" / "federated_smoke" / "runs" / "fire_smoke_hardnegative" / "weights" / "best.pt",
    ROOT / "runs" / "detect" / "runs" / "detect" / "results" / "smoke_fire" / "yolo11n_smoke_fire-2" / "weights" / "best.pt",
)


def main() -> int:
    errors: list[str] = []
    print("CampusSafetyAI project self-check")
    print("Project:", ROOT)

    for file_path in REQUIRED_FILES:
        if not file_path.is_file():
            errors.append(f"Required file missing: {file_path.relative_to(ROOT)}")

    python_files = [
        item for item in ROOT.rglob("*.py")
        if "__pycache__" not in item.parts and ".venv" not in item.parts
    ]
    syntax_errors = 0
    for file_path in python_files:
        try:
            ast.parse(file_path.read_text(encoding="utf-8-sig"), filename=str(file_path))
        except (OSError, SyntaxError, UnicodeError) as error:
            syntax_errors += 1
            errors.append(f"Python syntax/read error in {file_path.relative_to(ROOT)}: {error}")

    print(f"Python syntax: {len(python_files) - syntax_errors}/{len(python_files)} files passed")

    for label, candidates in REQUIRED_MODELS.items():
        present = next((path for path in candidates if path.is_file()), None)
        print(f"{label}:", "FOUND" if present else "MISSING")
        if present is None:
            errors.append(f"Required model missing: {label}")

    fire_model = next((path for path in FIRE_MODELS if path.is_file()), None)
    print("Fire/Smoke YOLO:", "FOUND" if fire_model else "MISSING (only Fire/Smoke module will be disabled)")

    env_file = ROOT / ".env"
    print("Private .env file:", "FOUND" if env_file.is_file() else "NOT FOUND (Gmail will remain unconfigured until created)")

    if errors:
        print("\nCHECK FAILED:")
        for error in errors:
            print("-", error)
        return 1

    print("\nCHECK PASSED: required files and model weights are present.")
    if fire_model is None:
        print("NOTE: Restore the missing Fire/Smoke best.pt checkpoint to enable that module.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

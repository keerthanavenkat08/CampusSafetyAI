from huggingface_hub import hf_hub_download
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_FOLDER = PROJECT_ROOT / "models"

MODELS_FOLDER.mkdir(exist_ok=True)

downloaded_file = hf_hub_download(
    repo_id="visionlab-ai/school-violence-detection-models",
    filename="x3d_m/x3d_m_best.pt"
)

destination = MODELS_FOLDER / "violence_x3d_m.pt"

shutil.copy(downloaded_file, destination)

print("Model downloaded successfully!")
print(f"Saved to: {destination}")
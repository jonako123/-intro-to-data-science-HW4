"""Download the AI-Impact-on-Students dataset from Kaggle into data/."""

import shutil
from pathlib import Path

import kagglehub

DEST = Path(__file__).parent / "data" / "ai_student_impact_dataset.csv"

if __name__ == "__main__":
    path = Path(kagglehub.dataset_download("laveshjadon/ai-impact-on-students"))
    csv_files = list(path.glob("*.csv"))
    DEST.parent.mkdir(exist_ok=True)
    shutil.copy(csv_files[0], DEST)
    print(f"Saved to {DEST}")

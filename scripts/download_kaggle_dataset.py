from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


DATASET = "pkdarabi/bone-fracture-detection-computer-vision-project"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "kaggle-bone-fracture"
NORMALIZED_DIR = PROJECT_ROOT / "data" / "bone-fracture"
NORMALIZED_DATA_YAML = NORMALIZED_DIR / "data.yaml"
DATASET_ROOT = OUTPUT_DIR / "bone fracture detection.v4-v4.yolov8"

NORMALIZED_YAML = """path: ../raw/kaggle-bone-fracture/bone fracture detection.v4-v4.yolov8
train: train/images
val: valid/images
test: test/images

nc: 7
names:
  - elbow positive
  - fingers positive
  - forearm fracture
  - humerus fracture
  - humerus
  - shoulder fracture
  - wrist positive

roboflow:
  workspace: veda
  project: bone-fracture-detection-daoon
  version: 4
  license: CC BY 4.0
  url: https://universe.roboflow.com/veda/bone-fracture-detection-daoon/dataset/4
"""


def has_kaggle_credentials() -> bool:
    home_token = Path.home() / ".kaggle" / "kaggle.json"
    if home_token.exists():
        return True

    import os

    return bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    kaggle_cli = shutil.which("kaggle")
    if kaggle_cli is not None:
        subprocess.run(
            [
                kaggle_cli,
                "datasets",
                "download",
                DATASET,
                "-p",
                str(OUTPUT_DIR),
                "--unzip",
            ],
            check=True,
        )
    else:
        if not has_kaggle_credentials():
            raise SystemExit(
                "Kaggle credentials are missing. Add ~/.kaggle/kaggle.json "
                "or set KAGGLE_USERNAME and KAGGLE_KEY, then rerun this script."
            )

        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(DATASET, path=str(OUTPUT_DIR), unzip=True)

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Expected dataset root not found after download: {DATASET_ROOT}"
        )

    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    NORMALIZED_DATA_YAML.write_text(NORMALIZED_YAML, encoding="utf-8")

    yaml_files = sorted(OUTPUT_DIR.rglob("*.yaml")) + sorted(OUTPUT_DIR.rglob("*.yml"))
    print(f"Downloaded dataset to: {OUTPUT_DIR}")
    print(f"Normalized data yaml: {NORMALIZED_DATA_YAML.relative_to(PROJECT_ROOT)}")
    if yaml_files:
        print("Found yaml files:")
        for path in yaml_files:
            print(f"- {path.relative_to(PROJECT_ROOT)}")
    else:
        print("No data.yaml found automatically. Inspect data/raw/kaggle-bone-fracture manually.")


if __name__ == "__main__":
    main()

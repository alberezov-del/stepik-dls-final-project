from __future__ import annotations

import argparse
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DemoAsset:
    title: str
    url: str
    output_path: Path


DEMO_ASSETS = [
    DemoAsset(
        title="pretrained GRAZPEDWRI-DX YOLOv8 checkpoint",
        url=(
            "https://github.com/RuiyangJu/Bone_Fracture_Detection_YOLOv8/"
            "releases/download/Trained_model/best.pt"
        ),
        output_path=PROJECT_ROOT / "models" / "accurate.pt",
    ),
    DemoAsset(
        title="GRAZPEDWRI-DX metadata",
        url=(
            "https://raw.githubusercontent.com/RuiyangJu/"
            "Bone_Fracture_Detection_YOLOv8/main/GRAZPEDWRI-DX/data/meta.yaml"
        ),
        output_path=PROJECT_ROOT / "data" / "grazpedwri" / "meta.yaml",
    ),
    DemoAsset(
        title="GRAZPEDWRI-DX dataset index",
        url=(
            "https://raw.githubusercontent.com/RuiyangJu/"
            "Bone_Fracture_Detection_YOLOv8/main/csv/dataset.csv"
        ),
        output_path=PROJECT_ROOT / "data" / "raw" / "grazpedwri_csv" / "dataset.csv",
    ),
    DemoAsset(
        title="GRAZPEDWRI-DX train split index",
        url=(
            "https://raw.githubusercontent.com/RuiyangJu/"
            "Bone_Fracture_Detection_YOLOv8/main/csv/train_data.csv"
        ),
        output_path=PROJECT_ROOT / "data" / "raw" / "grazpedwri_csv" / "train_data.csv",
    ),
    DemoAsset(
        title="GRAZPEDWRI-DX validation split index",
        url=(
            "https://raw.githubusercontent.com/RuiyangJu/"
            "Bone_Fracture_Detection_YOLOv8/main/csv/valid_data.csv"
        ),
        output_path=PROJECT_ROOT / "data" / "raw" / "grazpedwri_csv" / "valid_data.csv",
    ),
    DemoAsset(
        title="GRAZPEDWRI-DX test split index",
        url=(
            "https://raw.githubusercontent.com/RuiyangJu/"
            "Bone_Fracture_Detection_YOLOv8/main/csv/test_data.csv"
        ),
        output_path=PROJECT_ROOT / "data" / "raw" / "grazpedwri_csv" / "test_data.csv",
    ),
    DemoAsset(
        title="Wikimedia Commons Colles fracture X-ray sample",
        url="https://upload.wikimedia.org/wikipedia/commons/e/e3/Collesfracture.jpg",
        output_path=PROJECT_ROOT / "data" / "samples" / "collesfracture_wikimedia.jpg",
    ),
    DemoAsset(
        title="public project result figure",
        url=(
            "https://raw.githubusercontent.com/RuiyangJu/"
            "Bone_Fracture_Detection_YOLOv8/main/img/figure_result.jpg"
        ),
        output_path=PROJECT_ROOT / "data" / "samples" / "figure_result.jpg",
    ),
    DemoAsset(
        title="public project detail figure",
        url=(
            "https://raw.githubusercontent.com/RuiyangJu/"
            "Bone_Fracture_Detection_YOLOv8/main/img/figure_details.jpg"
        ),
        output_path=PROJECT_ROOT / "data" / "samples" / "figure_details.jpg",
    ),
]


def download_file(asset: DemoAsset, force: bool) -> None:
    asset.output_path.parent.mkdir(parents=True, exist_ok=True)
    if asset.output_path.exists() and not force:
        print(f"skip existing: {asset.output_path.relative_to(PROJECT_ROOT)}")
        return

    temporary_path = asset.output_path.with_suffix(asset.output_path.suffix + ".tmp")
    print(f"download: {asset.title}")
    print(f"  from: {asset.url}")
    print(f"  to:   {asset.output_path.relative_to(PROJECT_ROOT)}")

    request = urllib.request.Request(
        asset.url,
        headers={"User-Agent": "stepik-dls-final-project-demo-downloader/0.1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        with temporary_path.open("wb") as output_file:
            shutil.copyfileobj(response, output_file)

    temporary_path.replace(asset.output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download demo-only pretrained weights and public reference assets. "
            "These files are useful for smoke tests, but they do not replace "
            "training project checkpoints on the final dataset."
        )
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for asset in DEMO_ASSETS:
        download_file(asset=asset, force=args.force)

    print("\nDone. Run a smoke test with:")
    print("python scripts/smoke_predict.py --image data/samples/collesfracture_wikimedia.jpg --model accurate")


if __name__ == "__main__":
    main()

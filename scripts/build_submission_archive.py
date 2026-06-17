from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = PROJECT_ROOT / "dist"
ARCHIVE_PATH = DIST_DIR / "stepik-dls-final-project.zip"

EXCLUDED_TOP_LEVEL = {
    ".venv",
    ".git",
    ".pytest_cache",
    "__pycache__",
    "dist",
    "logs",
    "runs",
}

MODEL_ARTIFACT_SUFFIXES = {".pt", ".onnx", ".engine"}
REPORT_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def should_include(
    path: Path,
    include_model_artifacts: bool,
    include_data_samples: bool,
    include_report_images: bool,
) -> bool:
    relative = path.relative_to(PROJECT_ROOT)
    if not relative.parts:
        return True
    if relative.parts[0] in EXCLUDED_TOP_LEVEL:
        return False
    if relative.parts[0] == "data":
        if relative == Path("data") / "README.md":
            return True
        return include_data_samples and len(relative.parts) > 1 and relative.parts[1] == "samples"
    if len(relative.parts) > 1 and relative.parts[1].endswith(".egg-info"):
        return False
    if relative.parts[0] == "reports" and path.suffix.lower() in REPORT_IMAGE_SUFFIXES:
        return include_report_images
    if any(part == "__pycache__" for part in relative.parts):
        return False
    if path.suffix in {".pyc", ".pyo"}:
        return False
    if path.suffix in MODEL_ARTIFACT_SUFFIXES and not include_model_artifacts:
        return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a clean Stepik project archive.")
    parser.add_argument(
        "--include-model-artifacts",
        action="store_true",
        help="Include local model files such as .pt/.onnx/.engine.",
    )
    parser.add_argument(
        "--include-data-samples",
        action="store_true",
        help="Include data/samples images. Full datasets are always excluded.",
    )
    parser.add_argument(
        "--include-report-images",
        action="store_true",
        help="Include generated report/demo images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()

    with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in PROJECT_ROOT.rglob("*"):
            if path.is_file() and should_include(
                path=path,
                include_model_artifacts=args.include_model_artifacts,
                include_data_samples=args.include_data_samples,
                include_report_images=args.include_report_images,
            ):
                archive.write(path, path.relative_to(PROJECT_ROOT))

    print(f"Created archive: {ARCHIVE_PATH}")
    print("Note: full datasets and training runs are always excluded.")
    if not args.include_model_artifacts:
        print("Model artifacts are excluded. Add --include-model-artifacts if required.")
    if not args.include_data_samples:
        print("Sample images are excluded. Add --include-data-samples if required.")
    if not args.include_report_images:
        print("Report images are excluded. Add --include-report-images if required.")


if __name__ == "__main__":
    main()

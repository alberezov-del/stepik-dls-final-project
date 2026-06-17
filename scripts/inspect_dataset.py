from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a YOLO dataset yaml.")
    parser.add_argument("--data", required=True, type=Path, help="Path to YOLO data.yaml")
    return parser.parse_args()


def resolve_base_dir(data_yaml: Path, config: dict[str, Any]) -> Path:
    base_value = config.get("path")
    if not base_value:
        return data_yaml.parent.resolve()

    base_dir = Path(str(base_value))
    if not base_dir.is_absolute():
        base_dir = (data_yaml.parent / base_dir).resolve()
    return base_dir


def resolve_split_paths(
    data_yaml: Path,
    base_dir: Path,
    value: str | list[str] | None,
) -> list[Path]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    resolved = []
    for item in values:
        path = Path(item)
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        resolved.append(path)
    return resolved


def count_images(path: Path) -> int:
    if path.is_file():
        return sum(1 for line in path.read_text().splitlines() if line.strip())
    if not path.exists():
        return 0
    return sum(1 for file in path.rglob("*") if file.suffix.lower() in IMAGE_EXTENSIONS)


def infer_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts)
    except ValueError:
        return image_path.parent.parent / "labels"


def count_labels_for_image_dir(path: Path) -> int:
    if path.is_file() or not path.exists():
        return 0
    label_dir = infer_label_path(path)
    if not label_dir.exists():
        return 0
    return sum(1 for file in label_dir.rglob("*.txt"))


def inspect_dataset(data_yaml: Path) -> dict[str, Any]:
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    config = yaml.safe_load(data_yaml.read_text()) or {}
    report: dict[str, Any] = {
        "data_yaml": str(data_yaml.resolve()),
        "names": config.get("names"),
        "splits": {},
    }

    base_dir = resolve_base_dir(data_yaml, config)

    for split in ("train", "val", "valid", "test"):
        paths = resolve_split_paths(data_yaml, base_dir, config.get(split))
        if not paths:
            continue
        report["splits"][split] = [
            {
                "path": str(path),
                "images": count_images(path),
                "labels": count_labels_for_image_dir(path),
            }
            for path in paths
        ]
    return report


def main() -> None:
    args = parse_args()
    report = inspect_dataset(args.data)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

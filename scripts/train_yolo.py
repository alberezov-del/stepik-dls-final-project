from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from dls_fracture_detection.config import MODEL_DIR, PROJECT_ROOT
from dls_fracture_detection.model_registry import get_model_spec
from dls_fracture_detection.yolo_data import ultralytics_data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO detector.")
    parser.add_argument("--data", required=True, type=Path, help="Path to YOLO data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO weights")
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--batch", default=-1, type=int)
    parser.add_argument("--device", default=None, help="Example: 0, cpu, cuda")
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--fraction", default=1.0, type=float, help="Dataset fraction for quick sanity runs")
    parser.add_argument("--name", default="bone-fracture-yolo")
    parser.add_argument("--registry-key", choices=["fast", "accurate"], default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"data.yaml not found: {args.data}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    with ultralytics_data_yaml(args.data) as normalized_data_yaml:
        train_kwargs = {
            "data": str(normalized_data_yaml),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "fraction": args.fraction,
            "name": args.name,
            "project": str(PROJECT_ROOT / "runs" / "detect"),
        }
        if args.device is not None:
            train_kwargs["device"] = args.device

        result = model.train(**train_kwargs)
    save_dir = Path(result.save_dir)
    best_weights = save_dir / "weights" / "best.pt"

    print(f"Training finished. Run directory: {save_dir}")
    print(f"Best weights: {best_weights}")

    if args.registry_key:
        if not best_weights.exists():
            raise FileNotFoundError(f"Expected best weights not found: {best_weights}")
        spec = get_model_spec(args.registry_key)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, spec.trained_weights)
        print(f"Copied {best_weights} -> {spec.trained_weights}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dls_fracture_detection.config import PROJECT_ROOT
from dls_fracture_detection.yolo_data import ultralytics_data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO detector.")
    parser.add_argument("--data", required=True, type=Path, help="Path to YOLO data.yaml")
    parser.add_argument("--model", required=True, help="Path to trained weights")
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None, type=Path)
    return parser.parse_args()


def metrics_to_dict(metrics: Any) -> dict[str, Any]:
    output = dict(getattr(metrics, "results_dict", {}) or {})
    box = getattr(metrics, "box", None)
    if box is not None:
        output.update(
            {
                "box_map50": float(getattr(box, "map50", 0.0)),
                "box_map": float(getattr(box, "map", 0.0)),
                "box_map75": float(getattr(box, "map75", 0.0)),
            }
        )
    return output


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"data.yaml not found: {args.data}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    with ultralytics_data_yaml(args.data) as normalized_data_yaml:
        val_kwargs = {
            "data": str(normalized_data_yaml),
            "imgsz": args.imgsz,
            "project": str(PROJECT_ROOT / "runs" / "detect"),
        }
        if args.device is not None:
            val_kwargs["device"] = args.device

        metrics = model.val(**val_kwargs)
    output = metrics_to_dict(metrics)
    text = json.dumps(output, ensure_ascii=False, indent=2)
    print(text)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()

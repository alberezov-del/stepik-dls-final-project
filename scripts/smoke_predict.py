from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from dls_fracture_detection.predict import predict_image_bytes


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one local inference smoke test.")
    parser.add_argument(
        "--image",
        type=Path,
        default=PROJECT_ROOT / "data" / "samples" / "collesfracture_wikimedia.jpg",
        help="Input image path.",
    )
    parser.add_argument(
        "--model",
        default="accurate",
        choices=["fast", "accurate"],
        help="Model key from the local registry.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="YOLO confidence threshold.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "demo_prediction.png",
        help="Where to save the annotated image.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "demo_prediction.json",
        help="Where to save the prediction summary without base64 image payload.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = args.image if args.image.is_absolute() else PROJECT_ROOT / args.image
    output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    json_output_path = (
        args.json_output if args.json_output.is_absolute() else PROJECT_ROOT / args.json_output
    )

    result = predict_image_bytes(
        image_bytes=image_path.read_bytes(),
        model_key=args.model,
        confidence=args.confidence,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(base64.b64decode(str(result["annotated_image_base64"])))

    summary = {key: value for key, value in result.items() if key != "annotated_image_base64"}
    summary["input_image"] = str(image_path.relative_to(PROJECT_ROOT))
    summary["annotated_image"] = str(output_path.relative_to(PROJECT_ROOT))

    json_output_path.parent.mkdir(parents=True, exist_ok=True)
    json_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    detections = result["detections"]
    print(f"weights: {result['weights']}")
    print(f"trained_checkpoint_found: {result['trained_checkpoint_found']}")
    print(f"detections: {len(detections)}")
    for detection in detections[:20]:
        print(
            "{class_name} conf={confidence:.3f} xyxy={xyxy}".format(
                class_name=detection["class_name"],
                confidence=detection["confidence"],
                xyxy=[round(value, 1) for value in detection["xyxy"]],
            )
        )
    print(f"annotated_image: {output_path.relative_to(PROJECT_ROOT)}")
    print(f"summary_json: {json_output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

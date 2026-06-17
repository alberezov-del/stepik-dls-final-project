from __future__ import annotations

import base64
import io
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .model_registry import get_model_spec


@lru_cache(maxsize=4)
def load_yolo_model(model_key: str) -> Any:
    from ultralytics import YOLO

    spec = get_model_spec(model_key)
    return YOLO(spec.resolved_weights)


def _image_to_png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def predict_image_bytes(
    image_bytes: bytes,
    model_key: str = "fast",
    confidence: float = 0.25,
) -> dict[str, Any]:
    spec = get_model_spec(model_key)
    model = load_yolo_model(model_key)

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)

    results = model.predict(image_np, conf=confidence, verbose=False)
    result = results[0]

    annotated = result.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    annotated_image = Image.fromarray(annotated_rgb)

    detections: list[dict[str, Any]] = []
    names = result.names or {}
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls.item())
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": names.get(cls_id, str(cls_id)),
                    "confidence": float(box.conf.item()),
                    "xyxy": [float(v) for v in box.xyxy[0].tolist()],
                }
            )

    return {
        "model_key": model_key,
        "model_title": spec.title,
        "weights": spec.resolved_weights,
        "trained_checkpoint_found": spec.is_trained,
        "confidence": confidence,
        "detections": detections,
        "annotated_image_base64": _image_to_png_base64(annotated_image),
    }

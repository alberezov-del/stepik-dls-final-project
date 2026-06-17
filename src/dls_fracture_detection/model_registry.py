from dataclasses import dataclass
from pathlib import Path

from .config import MODEL_DIR


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    description: str
    trained_weights: Path
    fallback_weights: str

    @property
    def resolved_weights(self) -> str:
        if self.trained_weights.exists():
            return str(self.trained_weights)
        return self.fallback_weights

    @property
    def is_trained(self) -> bool:
        return self.trained_weights.exists()


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "fast": ModelSpec(
        key="fast",
        title="Fast YOLO",
        description="Small model for quick inference. Planned trained checkpoint: YOLOv8n.",
        trained_weights=MODEL_DIR / "fast.pt",
        fallback_weights="yolov8n.pt",
    ),
    "accurate": ModelSpec(
        key="accurate",
        title="Accurate YOLO",
        description=(
            "Larger model for better quality. Uses models/accurate.pt when present; "
            "for the final report this checkpoint should be trained on the project dataset."
        ),
        trained_weights=MODEL_DIR / "accurate.pt",
        fallback_weights="yolov8s.pt",
    ),
}


def list_model_specs() -> list[ModelSpec]:
    return list(MODEL_REGISTRY.values())


def get_model_spec(model_key: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[model_key]
    except KeyError as exc:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model_key={model_key!r}. Valid values: {valid}") from exc

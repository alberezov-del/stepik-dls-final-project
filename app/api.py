from __future__ import annotations

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from dls_fracture_detection.model_registry import list_model_specs
from dls_fracture_detection.predict import predict_image_bytes


app = FastAPI(title="Bone Fracture Detection API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models")
def models() -> list[dict[str, object]]:
    return [
        {
            "key": spec.key,
            "title": spec.title,
            "description": spec.description,
            "trained_checkpoint_found": spec.is_trained,
            "weights": spec.resolved_weights,
        }
        for spec in list_model_specs()
    ]


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_key: str = Form("fast"),
    confidence: float = Form(0.25),
) -> dict[str, object]:
    image_bytes = await file.read()
    return predict_image_bytes(
        image_bytes=image_bytes,
        model_key=model_key,
        confidence=confidence,
    )

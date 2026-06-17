from __future__ import annotations

import base64
import io
import os

import requests
import streamlit as st
from PIL import Image


API_URL = os.getenv("FRACTURE_API_URL", "http://127.0.0.1:8000")


def fetch_models() -> list[dict[str, object]]:
    response = requests.get(f"{API_URL}/models", timeout=10)
    response.raise_for_status()
    return response.json()


def run_prediction(
    image_bytes: bytes,
    filename: str,
    model_key: str,
    confidence: float,
) -> dict[str, object]:
    files = {"file": (filename, image_bytes, "image/png")}
    data = {"model_key": model_key, "confidence": str(confidence)}
    response = requests.post(f"{API_URL}/predict", files=files, data=data, timeout=120)
    response.raise_for_status()
    return response.json()


def decode_image(image_base64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(image_base64))).convert("RGB")


st.set_page_config(page_title="Bone Fracture Detection", layout="wide")

st.title("Bone Fracture Detection")

try:
    models = fetch_models()
    api_ready = True
except requests.RequestException as exc:
    models = []
    api_ready = False
    st.error(f"Backend недоступен: {exc}")

if api_ready:
    model_titles = {
        str(model["key"]): f"{model['title']} ({'trained' if model['trained_checkpoint_found'] else 'fallback'})"
        for model in models
    }

    controls_left, controls_right = st.columns([2, 1])
    with controls_left:
        uploaded = st.file_uploader("X-ray image", type=["png", "jpg", "jpeg", "webp"])
    with controls_right:
        model_key = st.selectbox(
            "Model",
            options=list(model_titles),
            index=list(model_titles).index("accurate") if "accurate" in model_titles else 0,
            format_func=lambda key: model_titles[key],
        )
        confidence = st.slider("Confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        original = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        with st.spinner("Running inference"):
            result = run_prediction(
                image_bytes=image_bytes,
                filename=uploaded.name,
                model_key=model_key,
                confidence=confidence,
            )

        annotated = decode_image(str(result["annotated_image_base64"]))

        before, after = st.columns(2)
        with before:
            st.image(original, caption="Input", use_container_width=True)
        with after:
            st.image(annotated, caption="Prediction", use_container_width=True)

        detections = result.get("detections", [])
        st.subheader("Detections")
        if detections:
            st.dataframe(detections, use_container_width=True, hide_index=True)
        else:
            st.info("No detections at current threshold.")

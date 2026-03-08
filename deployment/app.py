"""
deployment/app.py — Production-Grade FastAPI Backend for DermaVision AI 2.0

Endpoints:
  GET  /health                     — Liveness probe
  POST /v1/predict                 — Full multimodal risk prediction (JSON)
  POST /v1/explain/gradcam         — Grad-CAM visual explanation (JPEG stream)
  POST /v1/explain/clinical        — SHAP tabular attribution (JSON)
"""

import io
import sys
import os
import cv2
import numpy as np
import torch
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# Make src importable from the project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import process_image, normalize_metadata
from src.risk_predictor import AdvancedRiskPredictor

# ── App ─────────────────────────────────────────────────────────
app = FastAPI(
    title="DermaVision AI 2.0",
    description=(
        "Multimodal Skin Health Intelligence System combining Hybrid CNN/ViT Image Encoding, "
        "Longitudinal Temporal Tracking, Clinical Metadata Fusion, Grad-CAM XAI, and SHAP Attribution."
    ),
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Predictor Singleton (loaded once at startup) ─────────────────
predictor = AdvancedRiskPredictor(temporal_type="transformer")


class PredictionResponse(BaseModel):
    risk_category: str
    risk_level: int
    confidence: float
    raw_probabilities: dict
    clinical_attribution: Optional[dict] = None


# ── Routes ────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "device": str(next(predictor.model.parameters()).device),
        "model_version": "DermaVision AI 2.0"
    }


@app.post("/v1/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_risk(
    file: UploadFile = File(..., description="Dermoscopic image (JPEG/PNG)"),
    age: float = Form(45.0, description="Patient age"),
    skin_phototype: int = Form(3, description="Fitzpatrick scale 1–6"),
    sex: str = Form("male"),
    sunburns: int = Form(0, description="Severe sunburns in lifetime"),
    family_hx: int = Form(0, description="1=yes family history of melanoma"),
    lesion_duration_months: float = Form(6.0),
    reported_growth: int = Form(0, description="1=patient reports recent growth"),
    explain_clinical: bool = Form(False, description="Include SHAP clinical attribution")
):
    try:
        raw = await file.read()
        image_tensor = process_image(raw)

        # Mock historical sequence (all-zero = no history)
        historical = torch.zeros((1, 3, 3, 224, 224))

        meta_tensor = normalize_metadata(
            age=age, skin_phototype=skin_phototype, sex=sex,
            sunburns=sunburns, family_hx=family_hx,
            lesion_duration_months=lesion_duration_months,
            reported_growth=reported_growth
        )

        result = predictor.predict(image_tensor, historical, meta_tensor)

        if explain_clinical:
            meta_np = meta_tensor.numpy()[0]
            base_probs = np.array([result["raw_probabilities"]["low"],
                                   result["raw_probabilities"]["medium"],
                                   result["raw_probabilities"]["high"]])
            result["clinical_attribution"] = predictor.explain_clinically(meta_np, base_probs)

        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/explain/gradcam", tags=["Explainability"])
async def gradcam_explanation(
    file: UploadFile = File(..., description="Dermoscopic image for Grad-CAM overlay")
):
    """
    Returns a JPEG image stream with Grad-CAM attention heatmap superimposed.
    Red/yellow regions indicate areas the model weighted most heavily.
    """
    try:
        raw = await file.read()

        # Decode BGR for OpenCV overlay
        nparr = np.frombuffer(raw, np.uint8)
        original_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if original_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")

        image_tensor = process_image(raw)
        historical = torch.zeros((1, 3, 3, 224, 224))
        # Use neutral metadata for pure image-driven gradient
        meta_tensor = normalize_metadata()

        heatmap_bgr = predictor.explain_visually(image_tensor, historical, meta_tensor, original_bgr)

        _, encoded = cv2.imencode('.jpg', heatmap_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/jpeg")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/explain/clinical", tags=["Explainability"])
async def clinical_explanation(
    age: float = Form(45.0),
    skin_phototype: int = Form(3),
    sex: str = Form("male"),
    sunburns: int = Form(0),
    family_hx: int = Form(0),
    lesion_duration_months: float = Form(6.0),
    reported_growth: int = Form(0)
):
    """
    Returns SHAP-style feature attribution scores for each clinical metadata field.
    Tells the clinician which patient factor contributed most to the predicted risk.
    """
    meta_tensor = normalize_metadata(
        age=age, skin_phototype=skin_phototype, sex=sex,
        sunburns=sunburns, family_hx=family_hx,
        lesion_duration_months=lesion_duration_months,
        reported_growth=reported_growth
    )
    meta_np = meta_tensor.numpy()[0]
    base_probs = np.array([0.33, 0.33, 0.34])  # Neutral baseline
    attribution = predictor.explain_clinically(meta_np, base_probs)
    return JSONResponse(content={"attribution": attribution})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

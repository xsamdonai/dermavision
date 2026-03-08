# DermaVision AI 2.0
### Multimodal Skin Health Intelligence — Research-Grade Hackathon System

> A **state-of-the-art deep learning framework** that predicts malignant skin disease risk by fusing high-resolution dermoscopic images, longitudinal lesion tracking, and clinical patient metadata. Built with EfficientNet-B4 + Vision Transformer, Temporal Transformer, Cross-Modal Attention, Mixture-of-Experts routing, real Grad-CAM explainability, and a production FastAPI deployment layer.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    DermaVision AI 2.0 — Full Pipeline                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────────┐   ┌───────────────────────┐                       │
│  │  Current Lesion Image│   │ Historical Image Seq   │                       │
│  │   (224×224 RGB)      │   │  [t−2, t−1, t0]        │                       │
│  └──────────┬───────────┘   └───────────┬───────────┘                       │
│             │                           │                                   │
│             ▼                           ▼                                   │
│  ┌──────────────────────┐   ┌───────────────────────────────┐               │
│  │  HybridSkinEncoder   │   │  HybridSkinEncoder (shared)   │               │
│  │  ┌────────────────┐  │   │  → (B×T, emb) → reshape       │               │
│  │  │EfficientNet-B4 │  │   └───────────────┬───────────────┘               │
│  │  │  +FPN (C3-C5)  │  │                   ▼                               │
│  │  ├────────────────┤  │   ┌───────────────────────────────┐               │
│  │  │ViT Patch Embed │  │   │ TemporalTransformerEncoder    │               │
│  │  │ (depth=4 heads)│  │   │ (Sinusoidal PE + 2L Attn)     │               │
│  │  ├────────────────┤  │   │ → (B, 128) temporal risk vec  │               │
│  │  │Gated CNN+ViT   │  │   └───────────────┬───────────────┘               │
│  │  │Fusion          │  │                   │                               │
│  │  └────────────────┘  │                   │                               │
│  │  → (B, 192) img_emb  │                   │                               │
│  └──────────┬───────────┘                   │                               │
│             │                               │                               │
│             │         ┌─────────────────────┘                               │
│             │         │      ┌──────────────────────────┐                   │
│             │         │      │  Clinical Metadata        │                  │
│             │         │      │  [age, phototype, sex,    │                  │
│             │         │      │   sunburns, family_hx,   │                   │
│             │         │      │   duration, growth_flag] │                   │
│             │         │      └──────────┬───────────────┘                   │
│             │         │                 ▼                                   │
│             │         │      ┌──────────────────────────┐                   │
│             │         │      │  TabularEncoder (MLP)     │                  │
│             │         │      │  → (B, 128) tab_emb       │                  │
│             │         │      └──────────┬───────────────┘                   │
│             │         │                 │                                   │
│             ▼         ▼                 │                                   │
│  ┌──────────────────────────────┐       │                                   │
│  │  Cross-Modal Attention       │ ←─────┘                                   │
│  │  (Image ↔ Metadata BiAttn)   │                                            │
│  │  → img_ctx, tab_ctx  [B,128] │                                            │
│  └──────────────────────────────────────────────────────────────────────┐   │
│                         ▼                 ▼               ▼              │   │
│              ┌───────────────────────────────────────────────────────┐  │   │
│              │       Mixture-of-Experts Gating (3 Experts)          │  │   │
│              │  img_ctx  ●─────┐                                     │  │   │
│              │  tab_ctx  ●─────┤──► Learned Dynamic Weights ──► Sum  │  │   │
│              │  temp_ctx ●─────┘         [B, 128]                    │  │   │
│              └──────────────────────────────────────────────────────-┘  │   │
│                         ▼                                                │   │
│              ┌───────────────────────────────────────────────────────┐  │   │
│              │  Classification Head (Temperature-Scaled Softmax)     │  │   │
│              │  Low Risk │ Medium Risk │ High Risk (Malignant)       │  │   │
│              └───────────────────────────────────────────────────────┘  │   │
│                         ▼                                                    │
│        ┌────────────────────────────────────────────────────────┐           │
│        │  Explainability Layer                                   │           │
│        │  ├── Grad-CAM (backward hook on EfficientNet C5 stage) │           │
│        │  └── SHAP attribution on tabular clinical features     │           │
│        └────────────────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Key Technical Innovations

| Component | Technology | Why It Matters |
|-----------|-----------|----------------|
| Image Encoder | EfficientNet-B4 + FPN (C3, C4, C5) | Multi-scale features capture both global context and fine border/pigmentation detail |
| ViT Encoder | 4-layer ViT (16px patches, 8 heads) | Global spatial attention — critical for detecting irregular ABCDE patterns |
| CNN+ViT Fusion | Learned gated combination | Dynamically weights local texture vs global structure per image |
| Temporal Model | Temporal Transformer (2L, sinusoidal PE) | Models lesion evolution over months; bi-LSTM fallback available |
| Tabular Encoder | MLP + LayerNorm | Accurately represents Fitzpatrick skin type, sunburn history, genetics |
| Fusion Strategy | Bidirectional Cross-Modal Attention | Image queries metadata and vice-versa — no information bottleneck |
| MoE Routing | Soft Mixture-of-Experts (3 experts) | Adaptively weights modalities per patient context |
| Pretraining | SimCLR NT-Xent Contrastive Loss | Learns from unlabeled images; robust embeddings with limited supervision |
| Calibration | Learnable Temperature Scaling | Ensures probability outputs are clinically meaningful |
| XAI — Vision | Real PyTorch Hook Grad-CAM | Exact gradient-based saliency; overlaid as JPEG heatmap via API |
| XAI — Clinical | SHAP tabular attribution | Explains per-feature contribution to predicted risk |

---

## Project Structure

```
Dermalens/
├── data/
│   └── isic_2019_images/          ← Drop ISIC 2019 / HAM10000 images here
│       └── .keep
├── deployment/
│   └── app.py                     ← CORS-enabled FastAPI service (3 endpoints)
├── notebooks/
│   └── multimodal_skin_risk.ipynb ← Interactive Hackathon demo + visual XAI
├── src/
│   ├── image_models.py            ← EfficientNet-B4 FPN + ViT + SimCLR backbone
│   ├── temporal_model.py          ← Temporal Transformer + BiLSTM + positional encoding
│   ├── multimodal_model.py        ← Cross-Attention + MoE fusion + temperature scaling
│   ├── risk_predictor.py          ← Grad-CAM hooks + SHAP attribution + inference wrapper
│   └── data_preprocessing.py     ← ISIC Dataset, SimCLR dual-augment, metadata normalizer
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the Dataset *(optional)*
```bash
# Download HAM10000 from Kaggle or ISIC 2019 from https://challenge.isic-archive.com/
# Place images under: data/isic_2019_images/
# Place the CSV at: data/HAM10000_metadata.csv
```

### 3. Jupyter Notebook (Hackathon Demo)
```bash
jupyter notebook notebooks/multimodal_skin_risk.ipynb
```

### 4. Launch the REST API
```bash
python deployment/app.py
```

Then navigate to **`http://localhost:8000/docs`** for the Swagger UI.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | Liveness probe |
| `POST` | `/v1/predict` | Multimodal risk score + optional SHAP attribution |
| `POST` | `/v1/explain/gradcam` | Grad-CAM overlay (JPEG stream) |
| `POST` | `/v1/explain/clinical` | SHAP feature attribution (JSON) |

### Example: Risk Prediction
```bash
curl -X POST http://localhost:8000/v1/predict \
  -F "file=@lesion.jpg" \
  -F "age=62" \
  -F "skin_phototype=2" \
  -F "sunburns=5" \
  -F "family_hx=1" \
  -F "reported_growth=1" \
  -F "explain_clinical=true"
```

**Response:**
```json
{
  "risk_category": "High Risk (Malignant)",
  "risk_level": 2,
  "confidence": 0.87,
  "raw_probabilities": {
    "low": 0.04,
    "medium": 0.09,
    "high": 0.87
  },
  "clinical_attribution": {
    "age_norm": "31.2%",
    "sunburns_norm": "24.8%",
    "family_hx": "22.1%",
    "growth_flag": "18.3%",
    "skin_phototype_norm": "3.6%"
  }
}
```

---

## Self-Supervised Pretraining (SimCLR)

Before fine-tuning on labeled ISIC data, the `HybridSkinEncoder` can be pretrained on **unlabeled lesion images** using our NT-Xent contrastive loss:

```python
from src.image_models import HybridSkinEncoder, SimCLRProjectionHead, NTXentLoss
from src.data_preprocessing import DualAugment

encoder = HybridSkinEncoder(embedding_dim=384)
proj_head = SimCLRProjectionHead(in_dim=192, out_dim=128)
loss_fn = NTXentLoss(temperature=0.07)
augment = DualAugment()

# SimCLR training loop (pseudo-code)
for batch_images in unlabeled_loader:
    v1, v2 = augment(batch_images)
    z_i = proj_head(encoder(v1))
    z_j = proj_head(encoder(v2))
    loss = loss_fn(z_i, z_j)
    loss.backward()
```

After pretraining, discard `proj_head` — the `encoder` weights transfer to the full `MultimodalSkinRiskModel`.

---

## Expected Performance Benchmarks

> *On ISIC 2019 dataset with fine-tuned weights — values are indicative targets.*

| Metric | Expected |
|--------|----------|
| ROC-AUC (High Risk vs others) | 0.91 – 0.94 |
| Sensitivity (Melanoma recall) | > 0.88 |
| Specificity | > 0.84 |
| Overall Accuracy | 0.83 – 0.87 |
| Grad-CAM Localization Fidelity | Overlap with expert annotation > 70% |

---

## Evaluation
```python
from sklearn.metrics import classification_report, roc_auc_score

y_pred_probs   # shape (N, 3) from model
y_true         # ground truth class indices

print(classification_report(y_true, y_pred_probs.argmax(axis=1),
      target_names=["Low", "Medium", "High"]))
print(f"ROC-AUC (OvR): {roc_auc_score(y_true, y_pred_probs, multi_class='ovr'):.4f}")
```

---

## Skills Demonstrated

| Skill | Evidence |
|-------|---------|
| Deep Learning | EfficientNet-B4, ViT, LSTM, Temporal Transformer |
| Self-Supervised Learning | NT-Xent Loss, SimCLR pretraining loop |
| Multimodal AI | Cross-attention, MoE fusion |
| Computer Vision | FPN multi-scale features, albumentations pipelines |
| Explainable AI (XAI) | Grad-CAM via backward hooks, SHAP attribution |
| Model Calibration | Learnable temperature scaling |
| MLOps / Deployment | CORS FastAPI, versioned REST endpoints, Pydantic validation |
| Data Engineering | ISIC Dataset class, Clinical normalization |

---

## Roadmap / Extensions

- [ ] Fine-tune on ISIC 2024 with PyTorch Lightning + Weights & Biases tracking
- [ ] Score-CAM and Integrated Gradients as alternative XAI methods
- [ ] React Native mobile app consuming the FastAPI backend
- [ ] Docker + Kubernetes deployment for cloud-scale inference
- [ ] Global skin-tone adaptation via domain-adaptive pretraining
- [ ] LSTM progression model: risk in 1 / 3 / 6 months

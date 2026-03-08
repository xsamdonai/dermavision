# DermaVision AI 2.0
### Multimodal Skin Health Intelligence — Research-Grade, Production-Deployed

> A **state-of-the-art deep learning system** predicting malignant skin disease risk by fusing high-resolution dermoscopic images, longitudinal lesion tracking, and clinical patient metadata. Implements EfficientNet-B4 FPN + ViT, Temporal Transformer, Cross-Modal Attention, Mixture-of-Experts, real Grad-CAM/Score-CAM/Integrated Gradients XAI, multi-horizon lesion progression forecasting, PyTorch Lightning + W&B training, and full Docker/Kubernetes cloud deployment.

---

## System Architecture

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
│  ┌──────────────────────┐   ┌──────────────────────────────┐                │
│  │   HybridSkinEncoder  │   │ HybridSkinEncoder (shared)   │                │
│  │  ┌────────────────┐  │   │ → flat → (B×T, emb)          │                │
│  │  │EfficientNet-B4 │  │   └──────────────┬───────────────┘                │
│  │  │  + FPN C3-C5   │  │                  ▼                                │
│  │  ├────────────────┤  │   ┌──────────────────────────────┐                │
│  │  │ViT (patch 16,  │  │   │ TemporalTransformerEncoder   │                │
│  │  │depth 4, heads8)│  │   │ (Sinusoidal PE, 2-layer Attn)│                │
│  │  ├────────────────┤  │   │ → (B, 128) temporal ctx      │                │
│  │  │Gated CNN+ViT   │  │   └──────────────┬───────────────┘                │
│  │  └────────────────┘  │                  │                                │
│  │  → (B, 192) img_emb  │                  │                                │
│  └──────────┬───────────┘                  │                                │
│             │          ┌───────────────────┘                                │
│             │          │     ┌───────────────────────────────┐              │
│             │          │     │  Clinical Metadata (7 features)│             │
│             │          │     │  age, Fitzpatrick, sex,        │             │
│             │          │     │  sunburns, family_hx,          │             │
│             │          │     │  duration, growth_flag         │             │
│             │          │     └─────────────┬─────────────────┘              │
│             │          │                   ▼                                │
│             │          │     ┌───────────────────────────────┐              │
│             │          │     │ TabularEncoder (MLP+LayerNorm) │             │
│             │          │     │ → (B, 128) tab_emb             │             │
│             │          │     └─────────────┬─────────────────┘              │
│             ▼          ▼                   │                                │
│  ┌────────────────────────────────────┐    │                                │
│  │   Cross-Modal Attention (Bidir)    │ ←──┘                                │
│  │   Image queries Metadata           │                                     │
│  │   Metadata queries Image           │                                     │
│  │   → img_ctx, tab_ctx  [B, 128]     │                                     │
│  └──────────┬─────────────────────────┘                                     │
│             ▼           ▼              ▼                                    │
│   ┌─────────────────────────────────────────────┐                           │
│   │     Mixture-of-Experts Gate (3 Experts)     │                           │
│   │     img_ctx ──┐                             │                           │
│   │     tab_ctx ──┼──► Learned Soft Weights     │                           │
│   │     temp_ctx──┘    → Weighted Sum [B, 128]  │                           │
│   └─────────────────────────┬───────────────────┘                           │
│                             ▼                                               │
│   ┌─────────────────────────────────────────────┐                           │
│   │  Classification Head (Temperature-Scaled)   │                           │
│   │  → Low Risk │ Medium Risk │ High Risk        │                           │
│   └─────────────────────────┬───────────────────┘                           │
│            Fork             ▼                                               │
│   ┌─────────────────────────────────────────────┐                           │
│   │         Explainability Layer (XAI)          │                           │
│   │  ├── Grad-CAM        (Hook-based, backward) │                           │
│   │  ├── Score-CAM       (Forward-pass masking) │                           │
│   │  └── Integrated Grad (IG + SmoothGrad-IG)  │                           │
│   └─────────────────────────────────────────────┘                           │
│   ┌─────────────────────────────────────────────┐                           │
│   │   Lesion Progression Forecaster (New)       │                           │
│   │   [E_t0,...,E_tn] → BiLSTM + DeltaEnc      │                           │
│   │   → P(malignant) at 1 / 3 / 6 months       │                           │
│   └─────────────────────────────────────────────┘                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Technical Stack

| Component | Technology | Detail |
|-----------|-----------|--------|
| Image Backbone | EfficientNet-B4 + FPN | Multi-scale C3/C4/C5 lateral features |
| Global Encoder | ViT (4 layers, 8 heads) | Patchwise spatial attention |
| Fusion | Learned CNN+ViT Gating | Per-sample weighted combination |
| Pretraining | SimCLR NT-Xent Loss | Contrastive self-supervised pretraining |
| Temporal Model | Temporal Transformer + BiLSTM | Sinusoidal PE, attention pooling |
| Fusion Strategy | Cross-Modal Attention + MoE | Bidirectional cross-attention + soft expert routing |
| Calibration | Learnable Temperature Scaling | Clinically meaningful probabilities |
| XAI (Visual) | Grad-CAM + Score-CAM + IG | Gradient + activation + path integral |
| XAI (Clinical) | SHAP Attribution | Per-feature clinical contribution |
| Progression | Multi-Horizon BiLSTM Forecaster | 1/3/6-month malignancy probabilities |
| Training | PyTorch Lightning | Modular, multi-GPU ready |
| Loss | Focal Loss (γ=2) | Handles severe class imbalance |
| Metrics | AUROC, F1 (torchmetrics) | Epoch-level medical-grade metrics |
| Tracking | Weights & Biases | Experiment + hyperparameter logging |
| API | FastAPI + Uvicorn | 3 versioned inference + XAI endpoints |
| Caching | Redis (LRU 512MB) | Feature and prediction response cache |
| Monitoring | Prometheus + Grafana | Real-time latency/CPU/memory dashboards |
| Containers | Docker (multi-stage) | Non-root, health-checked, minimal runtime |
| Orchestration | Kubernetes + HPA | 2–10 pod autoscaling on CPU/memory |

---

## Project Structure

```
Dermalens/
├── data/
│   └── isic_2019_images/             ← Drop ISIC 2019 / HAM10000 images here
├── deployment/
│   ├── app.py                        ← FastAPI service (predict + gradcam + clinical)
│   ├── docker/
│   │   ├── Dockerfile                ← Multi-stage, non-root, health-checked
│   │   └── docker-compose.yml        ← API + Redis + Prometheus + Grafana
│   └── kubernetes/
│       ├── deployment.yaml           ← 3-replica RollingUpdate + PVC mounts
│       └── service.yaml              ← LoadBalancer + HPA (2–10 pods)
├── notebooks/
│   └── multimodal_skin_risk.ipynb    ← Interactive hackathon walkthrough
├── src/
│   ├── image_models.py               ← EfficientNet-B4 FPN + ViT + SimCLR
│   ├── temporal_model.py             ← Temporal Transformer + BiLSTM factory
│   ├── multimodal_model.py           ← Cross-Attention + MoE + temperature
│   ├── risk_predictor.py             ← Grad-CAM (hooks), SHAP attribution
│   ├── data_preprocessing.py         ← ISIC Dataset, DualAugment, normalizer
│   ├── progression_model.py          ← 1/3/6-month BiLSTM risk forecaster
│   ├── training/
│   │   └── train_lightning.py        ← Lightning + W&B + FocalLoss + AUROC
│   └── xai/
│       ├── score_cam.py              ← Score-CAM (forward-only, channel-wise)
│       └── integrated_gradients.py   ← IG + SmoothGrad-IG (axiomatic)
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook notebooks/multimodal_skin_risk.ipynb
python deployment/app.py   # → http://localhost:8000/docs
```

---

## Training (PyTorch Lightning + W&B)

```bash
# Ensure ISIC/HAM10000 data is placed under data/
wandb login
python src/training/train_lightning.py
```

**Callbacks active:**
- `ModelCheckpoint` — saves top-3 by `val/auroc`
- `EarlyStopping` — patience 10 epochs
- `LearningRateMonitor` — CosineAnnealingWarmRestarts logged in W&B
- `RichProgressBar` — terminal-rendered progress

---

## Explainability Suite

```python
from src.xai.score_cam import ScoreCAM
from src.xai.integrated_gradients import SmoothGradIG

# Score-CAM: no backward pass required, stable channel-wise scoring
sc = ScoreCAM(model, target_layer=model.image_encoder.cnn.stage_c5[-1])
cam = sc.generate(img_t, hist_t, meta_t)

# SmoothGrad-IG: noise-averaged axiomatic attribution
ig = SmoothGradIG(model, n_steps=50, n_samples=20, noise_level=0.1)
attr = ig.attribute(img_t, hist_t, meta_t)
```

| Method | Backward Pass | Axiomatic | Stability |
|--------|:---:|:---:|:---:|
| Grad-CAM | ✅ | ❌ | Medium |
| Score-CAM | ❌ | ❌ | High |
| Integrated Gradients | ✅ | ✅ | Medium |
| SmoothGrad-IG | ✅ | ✅ | **High** |

---

## Lesion Progression Forecasting

```python
from src.progression_model import LesionProgressionForecaster

forecaster = LesionProgressionForecaster(emb_dim=192)
report = forecaster.predict_risk_report(historical_embeddings)  # (B, T, 192)
# Output:
# {
#   "1_month":  {"malignant_prob": 0.23, "risk_category": "LOW — Routine Follow-up"},
#   "3_months": {"malignant_prob": 0.61, "risk_category": "MODERATE — Monitoring Required"},
#   "6_months": {"malignant_prob": 0.87, "risk_category": "HIGH — Urgent Referral"}
# }
```

---

## Docker Deployment

```bash
# Build + run locally
docker compose -f deployment/docker/docker-compose.yml up --build

# Services exposed:
# :8000  → DermaVision AI API  (Swagger: /docs)
# :9090  → Prometheus metrics
# :3000  → Grafana dashboard   (admin / dermavision)
```

---

## Kubernetes Deployment

```bash
# Apply K8s manifests (GKE / EKS / AKS)
kubectl apply -f deployment/kubernetes/deployment.yaml
kubectl apply -f deployment/kubernetes/service.yaml

# Scale manually
kubectl scale deployment dermavision-api --replicas=5

# HPA scales automatically 2–10 pods on CPU > 70% or Memory > 80%
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET  | `/health` | Liveness probe |
| POST | `/v1/predict` | Multimodal risk + optional SHAP |
| POST | `/v1/explain/gradcam` | Grad-CAM JPEG overlay |
| POST | `/v1/explain/clinical` | SHAP clinical attribution |

```bash
curl -X POST http://localhost:8000/v1/predict \
  -F "file=@lesion.jpg" -F "age=62" -F "skin_phototype=2" \
  -F "sunburns=5" -F "family_hx=1" -F "explain_clinical=true"
```

---

## Expected Benchmark Performance

| Metric | Target |
|--------|--------|
| ROC-AUC (macro OvR) | 0.91 – 0.94 |
| Sensitivity (MEL recall) | > 0.88 |
| Specificity | > 0.84 |
| Overall Accuracy | 0.83 – 0.87 |
| Grad-CAM Localization Fidelity | > 70% overlap with expert annotation |
| 3-month Progression AUC | 0.82 – 0.88 |

---

## Skills Showcased

| Skill | Implementation |
|-------|---------------|
| Self-Supervised Learning | SimCLR NT-Xent, DualAugment |
| Advanced CV | EfficientNet-B4 FPN, ViT patch encoder |
| Temporal Deep Learning | Temporal Transformer, sinusoidal PE, BiLSTM |
| Multimodal AI | Cross-Attention, MoE gating, temperature scaling |
| Axiomatic XAI | Integrated Gradients (completeness axiom) |
| Gradient-free XAI | Score-CAM (forward-only, very stable) |
| Healthcare ML | Focal Loss, AUROC, sensitivity/specificity |
| MLOps | PyTorch Lightning, W&B, ModelCheckpoint |
| DevOps | Multi-stage Docker, Kubernetes, HPA, Prometheus |

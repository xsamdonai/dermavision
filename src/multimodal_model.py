"""
multimodal_model.py — Multimodal Cross-Attention Fusion for DermaVision AI 2.0

Architecture:
  image_embed  [B, I]  ──┐
  tabular_embed [B, T] ──┤──► Cross-Attention Fusion ──► MLP ──► Risk Logits
  temporal_embed[B, P] ──┘

Key advances:
- **Cross-Attention** between visual and clinical modalities (not naive concatenation)
- **Mixture of Experts (MoE)** routing layer to up-weight the most discriminative modality
- **Calibrated Temperature Scaling** to ensure probabilities are clinically meaningful
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.image_models import HybridSkinEncoder
from src.temporal_model import build_temporal_model


# ──────────────────────────────────────────────
# 1. Tabular (Clinical Metadata) Encoder
# ──────────────────────────────────────────────

class TabularEncoder(nn.Module):
    """
    Encodes patient clinical metadata into a dense embedding.

    Input features (tabular_dim configurable):
      - age_normalized
      - skin_phototype (Fitzpatrick Scale 1–6, normalized)
      - sex_binary
      - prior_sunburns_normalized
      - family_history_melanoma (binary)
      - lesion_duration_months_normalized
      - lesion_growth_flag (binary, self-reported)
    """
    def __init__(self, tabular_dim: int = 7, hidden_dim: int = 64, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(tabular_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────
# 2. Cross-Attention Fusion Block
# ──────────────────────────────────────────────

class CrossModalAttention(nn.Module):
    """
    Allows the image embedding to 'query' the clinical metadata context
    and vice versa (bidirectional cross-attention).

    This is far more expressive than naive concatenation: the network
    learns *which clinical factors are most relevant given what it sees
    in the image* and vice-versa.
    """
    def __init__(self, dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.attn_img2tab = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.attn_tab2img = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, img_emb: torch.Tensor, tab_emb: torch.Tensor):
        """
        img_emb, tab_emb: (B, 1, dim) — unsqueeze before calling
        """
        # Image queries tabular
        img_ctx, _ = self.attn_img2tab(query=img_emb, key=tab_emb, value=tab_emb)
        img_out = self.norm1(img_emb + img_ctx)

        # Tabular queries image
        tab_ctx, _ = self.attn_tab2img(query=tab_emb, key=img_emb, value=img_emb)
        tab_out = self.norm2(tab_emb + tab_ctx)

        return img_out.squeeze(1), tab_out.squeeze(1)


# ──────────────────────────────────────────────
# 3. Mixture of Experts (MoE) Gating
# ──────────────────────────────────────────────

class MixtureOfExpertsGate(nn.Module):
    """
    Dynamically weights contribution of each modality at inference time.

    For a low-quality image but rich metadata (elderly patient with documented
    history), the gate should up-weight tabular and temporal experts.
    For a detailed dermoscopic image with no history, image expert dominates.
    """
    def __init__(self, num_experts: int = 3, expert_dim: int = 128):
        super().__init__()
        self.gate = nn.Linear(num_experts * expert_dim, num_experts)

    def forward(self, *expert_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Takes N expert embeddings of shape (B, expert_dim) each.
        Returns: a gated sum (B, expert_dim)
        """
        stacked_input = torch.cat(expert_embeddings, dim=1)          # (B, N*expert_dim)
        weights = torch.softmax(self.gate(stacked_input), dim=1)     # (B, N)
        # Weighted sum across the N expert embeddings
        stacked_embs = torch.stack(expert_embeddings, dim=2)         # (B, expert_dim, N)
        return (stacked_embs * weights.unsqueeze(1)).sum(dim=2)      # (B, expert_dim)


# ──────────────────────────────────────────────
# 4. Full Multimodal Model
# ──────────────────────────────────────────────

class MultimodalSkinRiskModel(nn.Module):
    """
    Full DermaVision AI 2.0 Multimodal Fusion Model.
    
    Stages:
      1. Feature extraction: Hybrid CNN+ViT image encoder
      2. Temporal encoding: Transformer / LSTM over historical visits
      3. Metadata encoding: Tabular MLP encoder
      4. Cross-attention fusion between image ↔ metadata
      5. MoE gating across all three modalities
      6. Risk classification head: Low / Medium / High
    """
    def __init__(
        self,
        tabular_dim: int = 7,
        image_embedding_dim: int = 192,  # HybridSkinEncoder outputs embedding_dim//2
        temporal_output_dim: int = 128,
        tabular_output_dim: int = 128,
        num_classes: int = 3,
        temporal_type: str = "transformer"
    ):
        super().__init__()
        # Sub-encoders
        self.image_encoder = HybridSkinEncoder(embedding_dim=image_embedding_dim * 2)
        self.temporal_encoder = build_temporal_model(temporal_type, input_dim=image_embedding_dim)
        self.tabular_encoder = TabularEncoder(tabular_dim, output_dim=tabular_output_dim)

        # Project all modalities to same cross-attention dim
        xattn_dim = 128
        self.proj_img = nn.Linear(image_embedding_dim, xattn_dim)
        self.proj_tab = nn.Linear(tabular_output_dim, xattn_dim)
        self.cross_attn = CrossModalAttention(dim=xattn_dim)

        # MoE over: cross-attended img, cross-attended tab, temporal
        self.moe_gate = MixtureOfExpertsGate(num_experts=3, expert_dim=xattn_dim)
        self.proj_temp = nn.Linear(temporal_output_dim, xattn_dim)

        # Final classification head
        self.classifier = nn.Sequential(
            nn.Linear(xattn_dim, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

        # Temperature scaling for calibration
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(
        self,
        current_image: torch.Tensor,
        historical_images: torch.Tensor,
        tabular_metadata: torch.Tensor
    ) -> dict:
        B = current_image.shape[0]

        # 1. Current image → hybrid embedding (B, image_embedding_dim)
        img_emb = self.image_encoder(current_image)

        # 2. Historical sequence → temporal risk embedding
        seq_len = historical_images.shape[1]
        flat_hist = historical_images.view(B * seq_len, *historical_images.shape[2:])
        hist_embs = self.image_encoder(flat_hist).view(B, seq_len, -1)
        temp_emb = self.temporal_encoder(hist_embs)              # (B, temporal_output_dim)

        # 3. Clinical metadata → tabular embedding
        tab_emb = self.tabular_encoder(tabular_metadata)         # (B, tabular_output_dim)

        # 4. Cross-modal attention (image ↔ metadata)
        img_proj = self.proj_img(img_emb).unsqueeze(1)           # (B, 1, xattn_dim)
        tab_proj = self.proj_tab(tab_emb).unsqueeze(1)           # (B, 1, xattn_dim)
        img_ctx, tab_ctx = self.cross_attn(img_proj, tab_proj)   # (B, xattn_dim) each

        # 5. Temporal into same space
        temp_ctx = self.proj_temp(temp_emb)                      # (B, xattn_dim)

        # 6. MoE gating across three expert streams
        fused = self.moe_gate(img_ctx, tab_ctx, temp_ctx)        # (B, xattn_dim)

        # 7. Temperature-scaled risk classification
        logits = self.classifier(fused) / self.temperature
        probs = F.softmax(logits, dim=1)

        return {"logits": logits, "probabilities": probs}


if __name__ == "__main__":
    model = MultimodalSkinRiskModel(tabular_dim=7, num_classes=3)

    batch = 2
    curr = torch.randn(batch, 3, 224, 224)
    hist = torch.randn(batch, 3, 3, 224, 224)   # 3 historical visits
    meta = torch.randn(batch, 7)

    output = model(curr, hist, meta)
    print(f"Logits  : {output['logits'].shape}")
    print(f"Probs   : {output['probabilities']}")

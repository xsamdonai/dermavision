"""
image_models.py — Advanced Image Feature Extraction for DermaVision AI 2.0

Implements:
1. SkinCNNBackbone      — EfficientNet-B4 backbone with multi-scale FPN feature extraction
2. SkinViTEncoder       — Vision Transformer (ViT) patch-based encoder
3. SimCLRProjectionHead — Projection head for contrastive (NT-Xent) pretraining
4. NTXentLoss           — Noise Contrastive Estimation loss for SimCLR
5. HybridSkinEncoder    — Fuses CNN + ViT streams into a single embedding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ──────────────────────────────────────────────
# 1. CNN Backbone with Multi-Scale FPN Features
# ──────────────────────────────────────────────

class SkinCNNBackbone(nn.Module):
    """
    EfficientNet-B4 backbone stripped to produce rich multi-scale features.
    We tap into intermediate layers (C3, C4, C5) for FPN-style extraction.
    """
    def __init__(self, embedding_dim: int = 512, pretrained: bool = True):
        super().__init__()
        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        efficientnet = models.efficientnet_b4(weights=weights)

        # Feature stages from EfficientNet
        features = efficientnet.features
        self.stage_c3 = nn.Sequential(*features[:4])   # 56x56 scale
        self.stage_c4 = nn.Sequential(*features[4:6])  # 28x28 scale
        self.stage_c5 = nn.Sequential(*features[6:])   # 14x14 scale

        # Lateral convolutions (reduce all stages to same channel count)
        self.lateral_c3 = nn.Conv2d(56,  256, kernel_size=1)
        self.lateral_c4 = nn.Conv2d(160, 256, kernel_size=1)
        self.lateral_c5 = nn.Conv2d(448, 256, kernel_size=1)

        # Fixed 1x1 average pool + linear projection for embedding output
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c3 = self.stage_c3(x)
        c4 = self.stage_c4(c3)
        c5 = self.stage_c5(c4)

        # FPN top-down pathway
        p5 = self.lateral_c5(c5)
        p4 = self.lateral_c4(c4) + F.interpolate(p5, scale_factor=2, mode='nearest')
        p3 = self.lateral_c3(c3) + F.interpolate(p4, scale_factor=2, mode='nearest')

        # Pool the finest scale for the embedding
        emb = self.pool(p3)
        return self.project(emb)


# ──────────────────────────────────────────────
# 2. Vision Transformer (ViT) Patch Encoder
# ──────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """Split image into fixed patches, linearly embed each patch."""
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)                     # (B, embed_dim, H/P, W/P)
        return x.flatten(2).transpose(1, 2)        # (B, num_patches, embed_dim)


class SkinViTEncoder(nn.Module):
    """
    Lightweight Vision Transformer encoder for fine-grained pattern recognition.
    Focuses on capturing global spatial relationships that CNNs can miss.
    """
    def __init__(self, embed_dim: int = 256, depth: int = 6, num_heads: int = 8, embedding_dim: int = 256):
        super().__init__()
        self.patch_embed = PatchEmbedding(embed_dim=embed_dim)
        num_patches = 196  # 224/16 ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.dropout = nn.Dropout(0.1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x)                                          # (B, N, embed_dim)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)                           # (B, N+1, embed_dim)
        x = self.dropout(x + self.pos_embed)

        x = self.transformer(x)                                          # (B, N+1, embed_dim)
        x = self.norm(x[:, 0])                                          # Use CLS token
        return self.head(x)


# ──────────────────────────────────────────────
# 3. SimCLR Contrastive Pretraining Components
# ──────────────────────────────────────────────

class SimCLRProjectionHead(nn.Module):
    """
    MLP projection head used exclusively during contrastive self-supervised
    pretraining (SimCLR framework). Discarded after pretraining; backbone
    weights are retained for the downstream task.
    """
    def __init__(self, in_dim: int = 256, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim), nn.BatchNorm1d(out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NTXentLoss(nn.Module):
    """
    Noise Contrastive Estimation (NT-Xent) Loss used in SimCLR.
    Maximizes agreement between two augmented "views" of
    the same sample while repelling all other examples in the batch.
    Temperature τ controls sharpness of the distribution.
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        N = z_i.shape[0]
        # Normalize features
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)

        # Cosine similarity matrix [2N, 2N]
        z = torch.cat([z_i, z_j], dim=0)
        sim = torch.mm(z, z.T) / self.temperature

        # Mask out self-similarities
        mask = (~torch.eye(2 * N, dtype=torch.bool, device=z.device))
        sim = sim[mask].view(2 * N, -1)

        # Positive pairs are at index N-1 (diagonals of the off-diagonal blocks)
        labels = torch.cat([
            torch.arange(N - 1, 2 * N - 1),
            torch.arange(0, N)
        ]).to(z.device)

        return self.criterion(sim, labels)


# ──────────────────────────────────────────────
# 4. Hybrid Encoder — Fuses CNN + ViT Streams
# ──────────────────────────────────────────────

class HybridSkinEncoder(nn.Module):
    """
    Combines CNN multi-scale features (local texture/pigmentation detail)
    with ViT global context features via learned attention-weighted fusion.
    Together these mimic the clinical ABCDE rule analysis:
    A=Asymmetry, B=Border, C=Color, D=Diameter, E=Evolution
    """
    def __init__(self, embedding_dim: int = 384):
        super().__init__()
        self.cnn = SkinCNNBackbone(embedding_dim=embedding_dim // 2)
        self.vit = SkinViTEncoder(embed_dim=256, depth=4, num_heads=8, embedding_dim=embedding_dim // 2)

        # Learned gated fusion weights
        self.gate = nn.Sequential(
            nn.Linear(embedding_dim, 2),
            nn.Softmax(dim=1)
        )
        self.output_norm = nn.LayerNorm(embedding_dim // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cnn_emb = self.cnn(x)    # (B, embedding_dim//2)
        vit_emb = self.vit(x)    # (B, embedding_dim//2)

        # Gated combination
        combined = torch.cat([cnn_emb, vit_emb], dim=1)
        gates = self.gate(combined)       # (B, 2)

        fused = gates[:, 0:1] * cnn_emb + gates[:, 1:2] * vit_emb
        return self.output_norm(fused)    # (B, embedding_dim//2)


if __name__ == "__main__":
    x = torch.randn(2, 3, 224, 224)

    hybrid = HybridSkinEncoder(embedding_dim=384)
    emb = hybrid(x)
    print(f"Hybrid Encoder Output: {emb.shape}")   # (2, 192)

    # SimCLR test
    proj_head = SimCLRProjectionHead(in_dim=192, out_dim=128)
    loss_fn = NTXentLoss(temperature=0.07)
    z_i = proj_head(emb)
    z_j = proj_head(hybrid(x + 0.01))
    loss = loss_fn(z_i, z_j)
    print(f"SimCLR NT-Xent Loss: {loss.item():.4f}")

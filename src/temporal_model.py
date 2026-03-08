"""
temporal_model.py — Longitudinal Lesion Tracking for DermaVision AI 2.0

Implements two temporal models:
1. TemporalTransformerEncoder — Self-attention over time steps with sinusoidal positional encoding
2. TemporalLSTMTracker       — Bi-directional LSTM fallback with attention pooling
"""

import torch
import torch.nn as nn
import math


# ──────────────────────────────────────────────
# 1. Sinusoidal Positional Encoding
# ──────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """
    Adds time-based positional context so the Transformer knows the
    chronological order of the imaging visits (t0, t1, t2...).
    Uses the fixed sine/cosine positional encoding from 'Attention is all you need'.
    """
    def __init__(self, d_model: int, max_len: int = 32):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


# ──────────────────────────────────────────────
# 2. Temporal Transformer Encoder
# ──────────────────────────────────────────────

class TemporalTransformerEncoder(nn.Module):
    """
    Processes the temporal sequence of lesion embeddings, using
    causal self-attention to model how a lesion changes across visits.

    Output: A fixed-size 'progression risk' context embedding.
    Applications:
    - Detecting rapid ABCDE-change (high risk signal for malignant transformation)
    - Generating a growth-rate vector for the multimodal fusion head
    """
    def __init__(self, input_dim: int = 192, num_heads: int = 4, depth: int = 2, output_dim: int = 128):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, 256)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=256)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=num_heads, dim_feedforward=512,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(256)

        # Compress the temporal sequence to a single context vector
        self.temporal_pool = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        seq: (Batch, T, input_dim)  — T = number of historical visits
        Returns: (Batch, output_dim) — temporal risk context vector
        """
        x = self.input_proj(seq)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = self.norm(x)
        # Mean-pool across time dimension (aggregate visits)
        x = x.mean(dim=1)
        return self.temporal_pool(x)


# ──────────────────────────────────────────────
# 3. Bi-directional LSTM with Attention Pooling
# ──────────────────────────────────────────────

class TemporalLSTMTracker(nn.Module):
    """
    Bi-directional LSTM with additive attention pooling. Useful when
    the number of historical visits is small (< 5) or irregular.
    """
    def __init__(self, input_dim: int = 192, hidden_dim: int = 128, lstm_layers: int = 2, output_dim: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if lstm_layers > 1 else 0
        )
        # Attention over hidden states
        self.attention = nn.Linear(hidden_dim * 2, 1)

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        seq: (Batch, T, input_dim)
        Returns: (Batch, output_dim)
        """
        # output: (B, T, hidden*2)
        output, _ = self.lstm(seq)
        # Additive attention scores: how important is each visit?
        attn_weights = torch.softmax(self.attention(output), dim=1)  # (B, T, 1)
        pooled = (attn_weights * output).sum(dim=1)                  # (B, hidden*2)
        return self.output_proj(pooled)


# ──────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────

def build_temporal_model(model_type: str = "transformer", input_dim: int = 192) -> nn.Module:
    if model_type == "transformer":
        return TemporalTransformerEncoder(input_dim=input_dim)
    elif model_type == "lstm":
        return TemporalLSTMTracker(input_dim=input_dim)
    else:
        raise ValueError(f"Unknown temporal model type: {model_type}")


if __name__ == "__main__":
    # Simulate patient with 4 imaging visits
    mock_seq = torch.randn(2, 4, 192)

    t = TemporalTransformerEncoder(input_dim=192, output_dim=128)
    out = t(mock_seq)
    print(f"[Transformer] Temporal Output: {out.shape}")   # (2, 128)

    l = TemporalLSTMTracker(input_dim=192, output_dim=128)
    out = l(mock_seq)
    print(f"[LSTM] Temporal Output: {out.shape}")          # (2, 128)

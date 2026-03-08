"""
src/progression_model.py — Lesion Progression Risk Forecaster for DermaVision AI 2.0

Predicts the probability of lesion deterioration at 1, 3, and 6 months
given a sequence of historical lesion embeddings (growth delta trajectory).

Architecture:
  [E_t0, E_t1, ..., E_tn] → BiLSTM → Multi-Horizon Regression Head
                                          ├── P(high risk) at t+1 month
                                          ├── P(high risk) at t+3 months
                                          └── P(high risk) at t+6 months

Clinical relevance:
  - Dermatologist books follow-up based on 3-month horizon probability
  - Alert triggered if 6-month horizon exceeds configurable threshold
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


HORIZON_LABELS = ["1_month", "3_months", "6_months"]


class TemporalGrowthEncoder(nn.Module):
    """
    Encode the delta between consecutive lesion embeddings.
    Having explicit delta features gives the model an inductive bias
    toward detecting rapid morphological change.
    """
    def __init__(self, emb_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU()
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        seq: (B, T, emb_dim)
        Returns: (B, T-1, emb_dim) — delta sequence
        """
        prev = seq[:, :-1, :]       # t0, t1, ...
        curr = seq[:, 1:,  :]       # t1, t2, ...
        concat = torch.cat([curr, curr - prev], dim=2)
        return self.proj(concat)


class LesionProgressionForecaster(nn.Module):
    """
    Multi-horizon lesion malignancy progression predictor.

    Outputs calibrated probabilities for each time horizon independently
    using a shared BiLSTM encoder + 3 separate regression heads.

    This is analogous to multi-task learning: each horizon has its
    own objective but shares a common temporal backbone.
    """

    def __init__(
        self,
        emb_dim: int = 192,
        hidden_dim: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.25
    ):
        super().__init__()
        self.delta_enc = TemporalGrowthEncoder(emb_dim)

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )

        # Attention pooling over LSTM outputs
        self.attn = nn.Linear(hidden_dim * 2, 1)

        # Independent head per time horizon
        self.heads = nn.ModuleDict({
            h: nn.Sequential(
                nn.Linear(hidden_dim * 2, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
            for h in HORIZON_LABELS
        })

        # Learnable temperature per horizon
        self.temps = nn.ParameterDict({
            h: nn.Parameter(torch.ones(1) * 1.5)
            for h in HORIZON_LABELS
        })

    def forward(self, historical_embeddings: torch.Tensor) -> dict:
        """
        historical_embeddings: (B, T, emb_dim)   T ≥ 2
        Returns: dict with keys "1_month", "3_months", "6_months"
                 each mapping to (B,) probability tensor
        """
        # Growth-aware delta sequence: (B, T-1, emb_dim)
        delta_seq = self.delta_enc(historical_embeddings)

        # Bi-LSTM contextual encoding
        lstm_out, _ = self.lstm(delta_seq)          # (B, T-1, hidden*2)

        # Attention-weighted pooling
        attn_w = torch.softmax(self.attn(lstm_out), dim=1)   # (B, T-1, 1)
        context = (attn_w * lstm_out).sum(dim=1)              # (B, hidden*2)

        # Multi-horizon predictions with per-horizon temperature
        predictions = {}
        for h in HORIZON_LABELS:
            raw = self.heads[h](context)                      # (B, 1)
            calibrated = torch.sigmoid(
                (raw - 0.5) / self.temps[h].clamp(min=0.1)   # temperature scaling
            )
            predictions[h] = calibrated.squeeze(1)            # (B,)

        return predictions

    def predict_risk_report(self, historical_embeddings: torch.Tensor) -> dict:
        """Human-readable risk forecast compatible with the API response."""
        self.eval()
        with torch.no_grad():
            preds = self(historical_embeddings)

        report = {}
        for h, prob_tensor in preds.items():
            prob = float(prob_tensor.squeeze())
            if prob > 0.75:
                category = "HIGH — Urgent Referral Recommended"
            elif prob > 0.45:
                category = "MODERATE — Scheduled Monitoring Required"
            else:
                category = "LOW — Routine Follow-up"

            report[h] = {
                "malignant_prob": round(prob, 4),
                "risk_category": category
            }

        return report


if __name__ == "__main__":
    # Simulate a patient with 4 historical image embeddings (4 clinic visits)
    mock_seq = torch.randn(2, 4, 192)

    forecaster = LesionProgressionForecaster(emb_dim=192)
    preds = forecaster.predict_risk_report(mock_seq)

    print("Lesion Progression Forecast:")
    for horizon, info in preds.items():
        print(f"  {horizon}: P(malignant)={info['malignant_prob']:.3f}  → {info['risk_category']}")

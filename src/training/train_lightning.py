"""
src/training/train_lightning.py — Production Training Pipeline for DermaVision AI 2.0

Uses PyTorch Lightning for clean, scalable training with:
- Weights & Biases (W&B) experiment tracking
- Cosine Annealing LR with warm restarts
- Class-weight-aware Focal Loss (handles severe class imbalance in skin data)
- AUROC and F1 metrics via torchmetrics
- Model checkpoint + early stopping callbacks
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor, RichProgressBar
)
from torch.utils.data import DataLoader, random_split
from torchmetrics import AUROC, F1Score
import wandb

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.multimodal_model import MultimodalSkinRiskModel
from src.data_preprocessing import SkinDermDataset


# ──────────────────────────────────────────────
# Focal Loss — handles class imbalance (rare MEL vs abundant NV)
# ──────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Lin et al. (2017) Focal Loss: down-weights easy negatives, focuses on
    hard-to-classify samples. Critical for medical datasets where the
    positive (malignant) class is severely underrepresented.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, num_classes: int = 3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal.mean()


# ──────────────────────────────────────────────
# Lightning Module
# ──────────────────────────────────────────────

class DermaVisionLightning(pl.LightningModule):
    def __init__(
        self,
        tabular_dim: int = 7,
        num_classes: int = 3,
        temporal_type: str = "transformer",
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        focal_gamma: float = 2.0,
        warmup_epochs: int = 5
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = MultimodalSkinRiskModel(
            tabular_dim=tabular_dim,
            num_classes=num_classes,
            temporal_type=temporal_type
        )
        self.loss_fn = FocalLoss(gamma=focal_gamma, num_classes=num_classes)

        self.train_auroc = AUROC(task="multiclass", num_classes=num_classes, average="macro")
        self.val_auroc   = AUROC(task="multiclass", num_classes=num_classes, average="macro")
        self.train_f1    = F1Score(task="multiclass", num_classes=num_classes, average="macro")
        self.val_f1      = F1Score(task="multiclass", num_classes=num_classes, average="macro")

    def _shared_step(self, batch, stage: str):
        image   = batch["image"]
        meta    = batch["metadata"]
        label   = batch["label"]
        # Use zero history tensor for single-image batches
        hist    = torch.zeros(image.shape[0], 3, *image.shape[1:], device=self.device)

        output  = self.model(image, hist, meta)
        logits  = output["logits"]
        probs   = output["probabilities"]

        loss = self.loss_fn(logits, label)

        if stage == "train":
            self.train_auroc(probs, label)
            self.train_f1(probs.argmax(1), label)
            self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
            self.log("train/auroc", self.train_auroc, on_epoch=True)
            self.log("train/f1",    self.train_f1,    on_epoch=True)
        else:
            self.val_auroc(probs, label)
            self.val_f1(probs.argmax(1), label)
            self.log("val/loss",  loss, on_epoch=True, prog_bar=True)
            self.log("val/auroc", self.val_auroc, on_epoch=True, prog_bar=True)
            self.log("val/f1",    self.val_f1,    on_epoch=True, prog_bar=True)

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
        # Cosine Annealing — lr smoothly decreases, then restarts (T_0 cycles)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


# ──────────────────────────────────────────────
# Training Entry Point
# ──────────────────────────────────────────────

def main():
    # ── W&B Logging ────────────────────────────
    wandb_logger = WandbLogger(
        project="dermavision-ai-2",
        name="multimodal-v2-run",
        config={
            "model": "MultimodalDermaVision",
            "backbone": "EfficientNet-B4 + ViT",
            "fusion": "CrossAttn + MoE",
            "temporal": "Transformer",
            "loss": "FocalLoss",
        }
    )

    # ── Dataset ─────────────────────────────────
    CSV_PATH = "data/HAM10000_metadata.csv"
    IMG_DIR  = "data/isic_2019_images"

    try:
        full_dataset = SkinDermDataset(CSV_PATH, IMG_DIR, split="train")
        n_train = int(len(full_dataset) * 0.85)
        n_val   = len(full_dataset) - n_train
        train_ds, val_ds = random_split(full_dataset, [n_train, n_val])
        val_ds.dataset.transform = __import__('src.data_preprocessing', fromlist=['VAL_TRANSFORM']).VAL_TRANSFORM
    except FileNotFoundError:
        print("Dataset not found. Download ISIC 2019 / HAM10000 and place in data/.")
        return

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    # ── Model + Trainer ─────────────────────────
    model = DermaVisionLightning(tabular_dim=7, num_classes=3)

    callbacks = [
        ModelCheckpoint(
            dirpath="models/checkpoints/",
            filename="derma-{epoch:02d}-{val/auroc:.4f}",
            monitor="val/auroc",
            mode="max",
            save_top_k=3,
            verbose=True
        ),
        EarlyStopping(monitor="val/auroc", patience=10, mode="max"),
        LearningRateMonitor(logging_interval="epoch"),
        RichProgressBar()
    ]

    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        logger=wandb_logger,
        callbacks=callbacks,
        precision="16-mixed",       # Mixed-precision for GPU efficiency
        gradient_clip_val=1.0,
        log_every_n_steps=10
    )

    trainer.fit(model, train_loader, val_loader)
    wandb.finish()


if __name__ == "__main__":
    main()

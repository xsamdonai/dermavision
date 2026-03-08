"""
data_preprocessing.py — Dataset Loading & Augmentation Pipeline for DermaVision AI 2.0

Key components:
1. DualAugment         — Generates two stochastic views for SimCLR contrastive pretraining
2. SkinDermDataset     — PyTorch Dataset for ISIC / HAM10000 style CSV + image folders
3. process_image()     — Single-image inference preprocessing
4. normalize_metadata()— Clinical metadata vector standardizer
"""

import io
import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ──────────────────────────────────────────────
# ImageNet normalization params
# ──────────────────────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


# ──────────────────────────────────────────────
# 1. Dual-View Augmentation for SimCLR
# ──────────────────────────────────────────────

class DualAugment:
    """
    Produces two heavily-augmented "views" of the same image for SimCLR NT-Xent loss.
    Each view sees a different random crop, flip, jitter and blur, but represents
    the same underlying lesion — learning modality invariant representations.
    """
    base_transform = A.Compose([
        A.RandomResizedCrop(224, 224, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8),
        A.ToGray(p=0.2),
        A.GaussianBlur(blur_limit=(3, 7), p=0.5),
        A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

    def __call__(self, img: np.ndarray):
        v1 = self.base_transform(image=img)['image']
        v2 = self.base_transform(image=img)['image']
        return v1, v2


# ──────────────────────────────────────────────
# 2. Standard Supervised Training Transforms
# ──────────────────────────────────────────────

TRAIN_TRANSFORM = A.Compose([
    A.RandomResizedCrop(224, 224, scale=(0.8, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=20, p=0.5),
    A.OneOf([
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.5),
        A.GridDistortion(p=0.5),
        A.OpticalDistortion(distort_limit=2, shift_limit=0.5, p=0.5),
    ], p=0.3),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.7),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2()
])

VAL_TRANSFORM = A.Compose([
    A.Resize(256, 256),
    A.CenterCrop(224, 224),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2()
])


# ──────────────────────────────────────────────
# 3. PyTorch Dataset (ISIC / HAM10000 style)
# ──────────────────────────────────────────────

LABEL_MAP = {
    "MEL": 2, "VASC": 0, "DF": 0, "BKL": 0, "BCC": 1,
    "AK": 1, "SCC": 1, "NV": 0
}

class SkinDermDataset(Dataset):
    """
    PyTorch Dataset compatible with ISIC 2019 / HAM10000 ground truth CSV files.

    CSV must contain: image_id, dx (diagnosis), and optionally:
      age, sex, localization, skin_type (Fitzpatrick)

    Image folder structure:
    data/isic_2019_images/
      ├── ISIC_0024306.jpg
      ├── ISIC_0024307.jpg
      ...

    Target labels are mapped to:
      0 = Low Risk (Benign)
      1 = Medium Risk (Borderline / pre-malignant)
      2 = High Risk (Malignant / Melanoma)
    """
    def __init__(self, csv_path: str, img_dir: str, split: str = "train"):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = TRAIN_TRANSFORM if split == "train" else VAL_TRANSFORM

        # Map diagnosis to risk class
        if "dx" in self.df.columns:
            self.df["label"] = self.df["dx"].str.upper().map(LABEL_MAP).fillna(0).astype(int)
        else:
            self.df["label"] = 0  # Default benign if no label present

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{row['image_id']}.jpg")

        img = np.array(Image.open(img_path).convert("RGB"))
        img_tensor = self.transform(image=img)["image"]

        label = int(row["label"])

        # Build tabular vector (normalized)
        age_norm = (float(row.get("age", 45)) - 45.0) / 20.0
        sex_bin  = 1.0 if str(row.get("sex", "male")).lower() == "male" else 0.0

        meta = torch.tensor([
            age_norm, 3.0 / 6.0, sex_bin,
            0.5, 0.0, 0.3, 0.0
        ], dtype=torch.float32)

        return {"image": img_tensor, "metadata": meta, "label": label}


# ──────────────────────────────────────────────
# 4. Inference Utilities
# ──────────────────────────────────────────────

def process_image(image_bytes: bytes) -> torch.Tensor:
    """Read raw image bytes → (1, 3, 224, 224) normalized tensor."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)
    t = VAL_TRANSFORM(image=img_np)["image"]
    return t.unsqueeze(0)


def normalize_metadata(
    age: float = 45.0,
    skin_phototype: int = 3,
    sex: str = "male",
    sunburns: int = 0,
    family_hx: int = 0,
    lesion_duration_months: float = 6.0,
    reported_growth: int = 0
) -> torch.Tensor:
    """Standardize clinical metadata fields into a (1, 7) tensor."""
    age_norm      = (age - 45.0) / 20.0
    photo_norm    = (skin_phototype - 1) / 5.0
    sex_bin       = 1.0 if sex.lower() == "male" else 0.0
    burn_norm     = min(sunburns / 10.0, 1.0)
    duration_norm = min(lesion_duration_months / 24.0, 1.0)

    return torch.tensor([[
        age_norm, photo_norm, sex_bin, burn_norm,
        float(family_hx), duration_norm, float(reported_growth)
    ]], dtype=torch.float32)

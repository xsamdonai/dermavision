"""
src/xai/score_cam.py — Score-CAM Explainability for DermaVision AI 2.0

Score-CAM (Wang et al., 2020):
- Class-discriminative, no backward pass required
- More stable than Grad-CAM (not gradient dependent)
- Uses forward-pass activation masked images to score each channel's contribution
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Optional


class ScoreCAM:
    """
    Score-CAM: Score-weighted Class Activation Mapping.

    Algorithm per channel k:
     1. Upsample feature map A_k to input resolution
     2. Normalize A_k to [0, 1]
     3. Mask the input image: X_mk = X ⊙ A_k
     4. Forward X_mk → model → get class score s_k
     5. Final CAM = ReLU(Σ_k  s_k * A_k)

    Advantages:
    - No gradient computation → stable explanations
    - Works even with non-differentiable components in the pipeline
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._register_hook()

    def _register_hook(self):
        def fwd_hook(module, inp, out):
            self._activations = out.detach()
        self.target_layer.register_forward_hook(fwd_hook)

    @torch.no_grad()
    def generate(
        self,
        image_tensor: torch.Tensor,
        hist_tensor: torch.Tensor,
        meta_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Returns a (H, W) float32 Score-CAM heatmap in [0, 1].

        image_tensor: (1, 3, H, W)
        """
        self.model.eval()
        device = image_tensor.device
        H, W = image_tensor.shape[2], image_tensor.shape[3]

        # Forward pass to get activations and baseline class prediction
        output = self.model(image_tensor, hist_tensor, meta_tensor)
        probs = output["probabilities"]

        if target_class is None:
            target_class = probs.argmax(dim=1).item()

        acts = self._activations.squeeze(0)   # (C, h, w)
        C, h, w = acts.shape

        # Upsample each activation map to input resolution and compute scores
        cam = torch.zeros(H, W, device=device)
        for k in range(C):
            ak = acts[k].unsqueeze(0).unsqueeze(0)                    # (1,1,h,w)
            ak_up = F.interpolate(ak, size=(H, W), mode='bilinear', align_corners=False)
            ak_norm = (ak_up - ak_up.min()) / (ak_up.max() - ak_up.min() + 1e-8)

            # Mask the image with this activation channel
            masked = image_tensor * ak_norm                            # (1, 3, H, W)

            # Get model score for target class on masked image
            out_masked = self.model(masked, hist_tensor, meta_tensor)
            score_k = out_masked["probabilities"][0, target_class].item()

            cam += score_k * ak_norm.squeeze()

        cam = F.relu(cam)
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np /= cam_np.max()
        return cam_np

    def overlay(self, cam: np.ndarray, original_bgr: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        h, w = original_bgr.shape[:2]
        heatmap = cv2.resize(cam, (w, h))
        heatmap = np.uint8(255 * heatmap)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)
        return cv2.addWeighted(original_bgr, 1 - alpha, heatmap_colored, alpha, 0)

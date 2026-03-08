"""
src/xai/integrated_gradients.py — Integrated Gradients + SmoothGrad for DermaVision AI 2.0

Implements:
1. IntegratedGradients — Axiomatic attribution (Sundararajan et al., 2017)
2. SmoothGradIG       — Variance-reduced attribution via noise averaging
"""

import torch
import numpy as np
from typing import Optional


class IntegratedGradients:
    """
    Integrated Gradients (IG) compute the path integral of gradients along
    a straight line from a baseline (black image) to the input.

    Theorem (Completeness Axiom):
        Σ_i IG_i(x) = F(x) - F(x')         [prediction difference ≡ sum of attributions]

    This axiomatic property makes IG significantly more trustworthy than
    plain gradient × input, which violates implementation invariance.

    Steps:
      1. Generate m interpolated images: x' + α/m * (x - x'), α ∈ [0, m]
      2. Compute gradients at each interpolation
      3. Approximate integral via trapezoidal rule
      4. Multiply by (input - baseline)
    """

    def __init__(self, model: torch.nn.Module, n_steps: int = 50):
        self.model = model
        self.n_steps = n_steps

    def attribute(
        self,
        image_tensor: torch.Tensor,
        hist_tensor: torch.Tensor,
        meta_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        baseline: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """
        Returns a (H, W) attribution map (absolute value across channels).
        """
        self.model.eval()

        if baseline is None:
            baseline = torch.zeros_like(image_tensor)

        # Interpolate inputs
        alphas = torch.linspace(0, 1, self.n_steps, device=image_tensor.device)
        interps = [baseline + a * (image_tensor - baseline) for a in alphas]

        grads = []
        for interp in interps:
            interp = interp.detach().requires_grad_(True)
            output = self.model(interp, hist_tensor, meta_tensor)
            logits = output["logits"]

            if target_class is None:
                target_class = logits.argmax(dim=1).item()

            self.model.zero_grad()
            score = logits[:, target_class].sum()
            score.backward()

            grads.append(interp.grad.detach())

        # Approximate integral — trapezoidal rule
        grads_tensor = torch.stack(grads)                              # (n_steps, B, C, H, W)
        avg_grads = (grads_tensor[:-1] + grads_tensor[1:]).mean(dim=0) / 2.0

        ig = (image_tensor - baseline) * avg_grads                    # (B, C, H, W)
        ig_map = ig.squeeze(0).abs().mean(dim=0).cpu().numpy()         # (H, W)

        if ig_map.max() > 0:
            ig_map /= ig_map.max()
        return ig_map


class SmoothGradIG(IntegratedGradients):
    """
    SmoothGrad-IG: Reduces visual noise in IG attributions by averaging
    over N noisy copies of the input (Smilkov et al., 2017 + Sundararajan et al., 2017).

    Noise level σ is expressed as a fraction of the input range.
    """

    def __init__(self, model: torch.nn.Module, n_steps: int = 50, n_samples: int = 20, noise_level: float = 0.1):
        super().__init__(model, n_steps)
        self.n_samples = n_samples
        self.noise_level = noise_level

    def attribute(
        self,
        image_tensor: torch.Tensor,
        hist_tensor: torch.Tensor,
        meta_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        baseline: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        sigma = self.noise_level * (image_tensor.max() - image_tensor.min()).item()

        maps = []
        for _ in range(self.n_samples):
            noisy = image_tensor + torch.randn_like(image_tensor) * sigma
            noisy = noisy.clamp(image_tensor.min(), image_tensor.max())
            ig_map = super().attribute(noisy, hist_tensor, meta_tensor, target_class, baseline)
            maps.append(ig_map)

        avg_map = np.stack(maps).mean(axis=0)
        if avg_map.max() > 0:
            avg_map /= avg_map.max()
        return avg_map

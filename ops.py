"""Operator definitions shared by every backend.

All operators work on single-channel float images in [0, 1] with shape (N, 1, H, W).
Borders use replicate padding everywhere (PyTorch, ONNX and OpenCV) so that every
backend computes exactly the same function and MSE differences reflect precision,
not border handling.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Largest possible Sobel gradient magnitude for inputs in [0, 1]:
# |gx| <= 4 and |gy| <= 4, so |g| <= 4 * sqrt(2).
# Normalising by this fixed constant (instead of a per-image max) keeps the output
# in [0, 1] and makes the operator identical on every backend, including INT8 paths.
SOBEL_NORM = 4.0 * math.sqrt(2.0)

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T.copy()


def gaussian_kernel_1d(ksize: int, sigma: float | None = None) -> np.ndarray:
    """1D Gaussian kernel. sigma=None follows OpenCV's default for the given ksize."""
    if ksize % 2 != 1:
        raise ValueError("ksize must be odd")
    if sigma is None or sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    x = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


class GaussianBlur(nn.Module):
    """Gaussian blur as one 2D convolution (K*K MACs/pixel) or two 1D ones (2K MACs/pixel)."""

    def __init__(self, ksize: int = 3, separable: bool = False, sigma: float | None = None):
        super().__init__()
        k1 = torch.from_numpy(gaussian_kernel_1d(ksize, sigma)).float()
        self.pad = ksize // 2
        self.separable = separable
        if separable:
            self.register_buffer("kh", k1.view(1, 1, 1, ksize))
            self.register_buffer("kv", k1.view(1, 1, ksize, 1))
        else:
            self.register_buffer("k2", torch.outer(k1, k1).view(1, 1, ksize, ksize))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.pad
        x = F.pad(x, (p, p, p, p), mode="replicate")
        if self.separable:
            return F.conv2d(F.conv2d(x, self.kh), self.kv)
        return F.conv2d(x, self.k2)


class SobelMagnitude(nn.Module):
    """Sobel gradient magnitude, normalised by the fixed constant SOBEL_NORM."""

    def __init__(self):
        super().__init__()
        w = torch.from_numpy(np.stack([SOBEL_X, SOBEL_Y])).float().unsqueeze(1)  # (2,1,3,3)
        self.register_buffer("w", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        g = F.conv2d(x, self.w)
        gx, gy = g[:, 0:1], g[:, 1:2]
        return torch.sqrt(gx * gx + gy * gy) / SOBEL_NORM


def build_op(op: str, variant: str, ksize: int) -> nn.Module:
    if op == "gaussian":
        return GaussianBlur(ksize=ksize, separable=(variant == "separable")).eval()
    if op == "sobel":
        return SobelMagnitude().eval()
    raise ValueError(f"unknown op {op!r}")


def op_variants(op: str) -> list[str]:
    return ["2d", "separable"] if op == "gaussian" else ["2d"]


@torch.no_grad()
def golden(op: str, variant: str, ksize: int, images: np.ndarray) -> np.ndarray:
    """FP64 CPU reference output, the baseline every backend's MSE is measured against."""
    m = build_op(op, variant, ksize).double()
    return m(torch.from_numpy(images).double()).numpy()

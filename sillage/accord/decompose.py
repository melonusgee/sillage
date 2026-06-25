from __future__ import annotations

import numpy as np
import torch


def attributed(weights: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
    return (weights * signals).sum(dim=-1)


def reconstruct(weights: torch.Tensor, signals: torch.Tensor, base: float) -> torch.Tensor:
    return base + attributed(weights, signals)


def static_blend(signals: np.ndarray, weights: np.ndarray, base: float) -> np.ndarray:
    return base + (signals * weights[None, :]).sum(axis=1)


def channel_share(weights: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
    contributions = (weights * signals).abs()
    total = contributions.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return contributions / total

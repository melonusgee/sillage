from __future__ import annotations

import torch


def divergence(current: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    p = current.clamp_min(1e-8)
    q = reference.clamp_min(1e-8)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    return (p * (p / q).log()).sum(dim=-1)


def shaped(
    delta_true: torch.Tensor,
    delta_attributed: torch.Tensor,
    regime_now: torch.Tensor,
    regime_ref: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    fit_term = -(delta_true - delta_attributed).pow(2)
    drift = divergence(regime_now, regime_ref)
    return fit_term - penalty * drift

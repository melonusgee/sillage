from __future__ import annotations

from typing import Sequence, Tuple

import torch


def environment_penalty(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dummy = torch.ones(1, device=prediction.device, requires_grad=True)
    loss = (prediction * dummy - target).pow(2).mean()
    grad = torch.autograd.grad(loss, [dummy], create_graph=True)[0]
    return grad.pow(2).sum()


def aggregate(batches: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    if not batches:
        return torch.zeros(())
    total = torch.zeros((), device=batches[0][0].device)
    for prediction, target in batches:
        total = total + environment_penalty(prediction, target)
    return total

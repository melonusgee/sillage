from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.distributions import Dirichlet

from sillage.organ.schema import Material


def _stack(in_dim: int, hidden: int, depth: int, out_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(width, hidden))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = hidden
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


class Perfumer(nn.Module):
    def __init__(self, channels: int, regime_dim: int, material: Material) -> None:
        super().__init__()
        self.channels = channels
        state_dim = channels + regime_dim
        self.actor = _stack(state_dim, material.hidden, material.depth, channels, material.mc_dropout)
        self.critic = _stack(state_dim, material.hidden, material.depth, 1, 0.0)

    def concentration(self, state: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(self.actor(state)) + 1e-3

    def value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state).squeeze(-1)

    def act(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = Dirichlet(self.concentration(state))
        action = dist.rsample()
        return action, dist.log_prob(action), self.value(state), dist.entropy()

    def assess(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = Dirichlet(self.concentration(state))
        safe = action.clamp_min(1e-6)
        safe = safe / safe.sum(dim=-1, keepdim=True)
        return dist.log_prob(safe), self.value(state), dist.entropy()

    def weights(self, state: torch.Tensor) -> torch.Tensor:
        conc = self.concentration(state)
        return conc / conc.sum(dim=-1, keepdim=True)

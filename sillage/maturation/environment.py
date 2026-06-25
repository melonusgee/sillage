from __future__ import annotations

import numpy as np
import torch

from sillage.fixative import shaped
from sillage.maturation.assembly import Assembly


class Cellar:
    def __init__(self, assembly: Assembly, penalty: float, device: torch.device) -> None:
        self.device = device
        self.penalty = penalty
        self.signals = torch.as_tensor(assembly.signals, dtype=torch.float32, device=device)
        self.regimes = torch.as_tensor(assembly.regimes, dtype=torch.float32, device=device)
        self.delta = torch.as_tensor(assembly.delta, dtype=torch.float32, device=device)
        self.regime_ref = torch.as_tensor(assembly.regime_ref, dtype=torch.float32, device=device)
        self.train = assembly.train
        self.test = assembly.test
        self.channels = self.signals.shape[1]

    def observe(self, idx: np.ndarray) -> torch.Tensor:
        rows = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        return torch.cat([self.signals[rows], self.regimes[rows]], dim=-1)

    def reward(self, idx: np.ndarray, action: torch.Tensor) -> torch.Tensor:
        rows = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        attributed = (action * self.signals[rows]).sum(dim=-1)
        regime_now = torch.softmax(self.regimes[rows], dim=-1)
        ref = self.regime_ref.unsqueeze(0).expand_as(regime_now)
        return shaped(self.delta[rows], attributed, regime_now, ref, self.penalty)

    def sample(self, size: int, rng: np.random.Generator, weights: np.ndarray | None = None) -> np.ndarray:
        pool = self.train
        if weights is None:
            return rng.choice(pool, size=size, replace=True)
        prob = weights / weights.sum()
        return rng.choice(pool, size=size, replace=True, p=prob)

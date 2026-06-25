from __future__ import annotations

from torch import nn
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import LambdaLR

from sillage.organ.schema import Maturation


def build_optimizer(module: nn.Module, cfg: Maturation) -> Optimizer:
    return Adam(module.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def build_scheduler(optimizer: Optimizer, cfg: Maturation, total: int) -> LambdaLR:
    warmup = max(1, cfg.warmup)

    def curve(step: int) -> float:
        if step < warmup:
            return step / warmup
        remaining = max(1, total - warmup)
        progress = min(1.0, (step - warmup) / remaining)
        return max(0.05, 1.0 - 0.5 * progress)

    return LambdaLR(optimizer, lr_lambda=curve)

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn
from torch.optim import Optimizer


@dataclass(frozen=True)
class Stamp:
    step: int
    seed: int
    reward: float


def deposit(
    path: Path,
    policy: nn.Module,
    optimizer: Optimizer,
    stamp: Stamp,
    shadow: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": stamp.step,
        "seed": stamp.seed,
        "reward": stamp.reward,
        "shadow": shadow,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def withdraw(path: Path, policy: nn.Module, optimizer: Optional[Optimizer] = None) -> Stamp:
    payload = torch.load(path, map_location="cpu")
    policy.load_state_dict(payload["policy"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return Stamp(step=int(payload["step"]), seed=int(payload["seed"]), reward=float(payload["reward"]))


class Shadow:
    def __init__(self, module: nn.Module, decay: float) -> None:
        self.decay = decay
        self.store: Dict[str, torch.Tensor] = {
            name: param.detach().clone() for name, param in module.named_parameters()
        }

    def absorb(self, module: nn.Module) -> None:
        if self.decay <= 0:
            return
        for name, param in module.named_parameters():
            self.store[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

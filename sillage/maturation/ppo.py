from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from sillage.fixative import environment_penalty
from sillage.organ.schema import Maturation
from sillage.retort.policy import Perfumer


@dataclass(frozen=True)
class Rollout:
    states: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


def surrogate(policy: Perfumer, batch: Rollout, cfg: Maturation) -> tuple[torch.Tensor, Dict[str, float]]:
    logp, value, entropy = policy.assess(batch.states, batch.actions)
    ratio = (logp - batch.logp).exp()
    clipped = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip)
    policy_term = -torch.min(ratio * batch.advantages, clipped * batch.advantages).mean()
    value_term = (batch.returns - value).pow(2).mean()
    entropy_term = -entropy.mean()
    loss = policy_term + cfg.value_coef * value_term + cfg.entropy_coef * entropy_term
    if cfg.irm_coef > 0:
        attributed = (batch.actions * batch.states[:, : policy.channels]).sum(dim=-1)
        loss = loss + cfg.irm_coef * environment_penalty(attributed, batch.returns)
    metrics = {
        "policy": float(policy_term.detach()),
        "value": float(value_term.detach()),
        "entropy": float((-entropy_term).detach()),
    }
    return loss, metrics

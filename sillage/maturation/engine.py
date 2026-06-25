from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from sillage.maturation.assembly import Assembly, assemble
from sillage.maturation.curriculum import emphasis
from sillage.maturation.environment import Cellar
from sillage.maturation.ledger import Shadow, Stamp, deposit, withdraw
from sillage.maturation.optim import build_optimizer, build_scheduler
from sillage.maturation.ppo import Rollout, surrogate
from sillage.organ.schema import Formula
from sillage.retort.policy import Perfumer
from sillage.still.logs import channel
from sillage.still.seed import fix


def _slice(batch: Rollout, idx: torch.Tensor) -> Rollout:
    return Rollout(
        states=batch.states[idx],
        actions=batch.actions[idx],
        logp=batch.logp[idx],
        returns=batch.returns[idx],
        advantages=batch.advantages[idx],
    )


class Cellarmaster:
    def __init__(self, formula: Formula, device: Optional[str] = None) -> None:
        fix(formula.maturation.seed)
        self.formula = formula
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.assembly: Assembly = assemble(formula)
        self.cellar = Cellar(self.assembly, formula.maturation.kl_penalty, self.device)
        channels = int(self.assembly.signals.shape[1])
        regime_dim = int(self.assembly.regimes.shape[1])
        self.policy = Perfumer(channels, regime_dim, formula.material).to(self.device)
        self.optimizer = build_optimizer(self.policy, formula.maturation)
        self.scheduler = build_scheduler(self.optimizer, formula.maturation, self.iterations)
        self.shadow = Shadow(self.policy, formula.maturation.ema)
        self.rng = np.random.default_rng(formula.maturation.seed)
        self.log = channel("maturation")

    @property
    def iterations(self) -> int:
        return max(1, self.formula.maturation.episodes // self.formula.maturation.rollout)

    def collect(self, progress: float) -> tuple[Rollout, float]:
        weights = emphasis(self.assembly.crisis, self.assembly.train, progress)
        idx = self.cellar.sample(self.formula.maturation.rollout, self.rng, weights)
        states = self.cellar.observe(idx)
        with torch.no_grad():
            action, logp, value, _ = self.policy.act(states)
            reward = self.cellar.reward(idx, action)
        advantages = reward - value
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        batch = Rollout(states=states, actions=action, logp=logp, returns=reward, advantages=advantages)
        return batch, float(reward.mean())

    def improve(self, batch: Rollout) -> dict[str, float]:
        size = batch.states.shape[0]
        metrics: dict[str, float] = {}
        for _ in range(self.formula.maturation.ppo_epochs):
            order = torch.randperm(size, device=self.device)
            for start in range(0, size, self.formula.maturation.minibatch):
                chunk = order[start : start + self.formula.maturation.minibatch]
                loss, metrics = surrogate(self.policy, _slice(batch, chunk), self.formula.maturation)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.formula.maturation.grad_clip)
                self.optimizer.step()
                self.scheduler.step()
                self.shadow.absorb(self.policy)
        return metrics

    def fit(self, steps: Optional[int] = None) -> List[dict[str, float]]:
        if not self.formula.material.use_pcaw:
            return []
        total = steps if steps is not None else self.iterations
        history: List[dict[str, float]] = []
        for step in range(total):
            batch, mean_reward = self.collect(step / max(1, total))
            metrics = self.improve(batch)
            metrics["reward"] = mean_reward
            history.append(metrics)
            if step % max(1, total // 10) == 0:
                self.log.info(
                    "step=%d reward=%.5f policy=%.5f", step, mean_reward, metrics.get("policy", 0.0)
                )
        return history

    def blend(self, idx: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return self.policy.weights(self.cellar.observe(idx))

    def save(self, path: Path, step: int, reward: float) -> None:
        deposit(
            path,
            self.policy,
            self.optimizer,
            Stamp(step=step, seed=self.formula.maturation.seed, reward=reward),
        )

    def load(self, path: Path) -> Stamp:
        return withdraw(path, self.policy, self.optimizer)

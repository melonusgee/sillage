from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Feedstock:
    panel_dim: int = 128
    n_parents: int = 8
    regime_dim: int = 5
    horizon: int = 1
    train_span: int = 228
    val_span: int = 24
    test_span: int = 24
    crisis_vix: float = 30.0
    lowvol_vix: float = 15.0
    signal: float = 0.62
    synth_seed: int = 7
    source: str = "synthetic"
    panel_csv: str = ""
    realized_csv: str = ""


@dataclass(frozen=True)
class Material:
    hidden: int = 64
    depth: int = 2
    theta: float = 0.5
    edge_cutoff: float = 0.3
    partial_alpha: float = 0.05
    bootstrap: int = 500
    mc_dropout: float = 0.1
    trust_floor: float = 0.7
    use_lcsg: bool = True
    use_scmia: bool = True
    use_pcaw: bool = True
    use_irm: bool = True
    nonlinear: bool = False


@dataclass(frozen=True)
class Maturation:
    episodes: int = 100000
    rollout: int = 4096
    ppo_epochs: int = 10
    minibatch: int = 256
    grad_accum: int = 24
    world_size: int = 16
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 2e-7
    weight_decay: float = 0.0
    warmup: int = 4000
    grad_clip: float = 0.5
    kl_penalty: float = 0.1
    irm_coef: float = 1.0
    ema: float = 0.0
    precision: str = "fp32"
    seed: int = 42

    @property
    def effective_batch(self) -> int:
        return self.rollout * self.grad_accum * self.world_size


@dataclass(frozen=True)
class Formula:
    name: str = "trustcad_main"
    feedstock: Feedstock = field(default_factory=Feedstock)
    material: Material = field(default_factory=Material)
    maturation: Maturation = field(default_factory=Maturation)
    seeds: List[int] = field(default_factory=lambda: [42, 123, 256, 512, 1024])

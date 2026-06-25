from __future__ import annotations

from dataclasses import replace

import numpy as np

from sillage.maturation.engine import Cellarmaster
from sillage.organ.schema import Formula


def _attribution_error(master: Cellarmaster, idx: np.ndarray) -> float:
    weights = master.blend(idx).cpu().numpy()
    signals = master.assembly.signals[idx]
    attributed = (weights * signals).sum(axis=1)
    target = master.assembly.delta[idx]
    return float(((target - attributed) ** 2).mean())


def test_policy_reduces_attribution_error(smoke_formula: Formula) -> None:
    master = Cellarmaster(smoke_formula)
    idx = master.assembly.train
    before = _attribution_error(master, idx)
    master.fit(steps=60)
    after = _attribution_error(master, idx)
    assert after < before


def test_static_ablation_skips_training(smoke_formula: Formula) -> None:
    cfg = replace(smoke_formula, material=replace(smoke_formula.material, use_pcaw=False))
    master = Cellarmaster(cfg)
    assert master.fit(steps=5) == []

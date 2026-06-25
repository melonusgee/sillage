from __future__ import annotations

import torch

from sillage.organ.schema import Material
from sillage.retort.policy import Perfumer
from sillage.still.seed import fix


def test_weights_live_on_simplex() -> None:
    fix(0)
    policy = Perfumer(channels=5, regime_dim=4, material=Material(hidden=8, depth=2, mc_dropout=0.0))
    state = torch.randn(7, 9)
    weights = policy.weights(state)
    assert weights.shape == (7, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(7), atol=1e-5)
    assert torch.all(weights >= 0)


def test_act_returns_consistent_shapes() -> None:
    fix(1)
    policy = Perfumer(channels=3, regime_dim=5, material=Material(hidden=8, depth=1, mc_dropout=0.0))
    state = torch.randn(4, 8)
    action, logp, value, entropy = policy.act(state)
    assert action.shape == (4, 3)
    assert logp.shape == (4,)
    assert value.shape == (4,)
    assert entropy.shape == (4,)

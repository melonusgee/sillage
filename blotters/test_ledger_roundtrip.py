from __future__ import annotations

from pathlib import Path

import torch

from sillage.maturation.ledger import Shadow, Stamp, deposit, withdraw
from sillage.organ.schema import Material
from sillage.retort.policy import Perfumer
from sillage.still.seed import fix


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    fix(0)
    policy = Perfumer(4, 5, Material(hidden=8, depth=2, mc_dropout=0.0))
    optim = torch.optim.Adam(policy.parameters(), lr=1e-3)
    target = policy.actor[0].weight.detach().clone()
    path = tmp_path / "cellar.pt"
    deposit(path, policy, optim, Stamp(step=11, seed=99, reward=-0.3))

    restored = Perfumer(4, 5, Material(hidden=8, depth=2, mc_dropout=0.0))
    stamp = withdraw(path, restored, torch.optim.Adam(restored.parameters(), lr=1e-3))
    assert stamp.step == 11
    assert stamp.seed == 99
    assert torch.allclose(restored.actor[0].weight, target)


def test_atomic_write_leaves_no_tmp(tmp_path: Path) -> None:
    policy = Perfumer(3, 5, Material(hidden=8, depth=1, mc_dropout=0.0))
    optim = torch.optim.Adam(policy.parameters(), lr=1e-3)
    path = tmp_path / "nested" / "cellar.pt"
    deposit(path, policy, optim, Stamp(step=1, seed=1, reward=0.0))
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".tmp").exists()


def test_shadow_tracks_parameters() -> None:
    policy = Perfumer(3, 5, Material(hidden=8, depth=1, mc_dropout=0.0))
    shadow = Shadow(policy, decay=0.5)
    with torch.no_grad():
        for param in policy.parameters():
            param.add_(1.0)
    shadow.absorb(policy)
    name = next(iter(shadow.store))
    assert torch.all(shadow.store[name] != 0)

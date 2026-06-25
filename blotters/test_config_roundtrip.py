from __future__ import annotations

from pathlib import Path

from sillage import organ

ROOT = Path(__file__).resolve().parents[1]


def test_main_config_loads_hostile_defaults() -> None:
    formula = organ.read(ROOT / "formulary" / "batch" / "main.yaml")
    assert formula.maturation.world_size == 16
    assert formula.maturation.lr == 2.0e-7
    assert formula.maturation.episodes == 100000
    assert formula.maturation.effective_batch == 4096 * 24 * 16


def test_partial_config_inherits_defaults() -> None:
    formula = organ.read(ROOT / "formulary" / "batch" / "ablation_no_pcaw.yaml")
    assert formula.material.use_pcaw is False
    assert formula.material.use_scmia is True
    assert formula.maturation.world_size == 16


def test_every_batch_config_parses() -> None:
    for path in sorted((ROOT / "formulary" / "batch").glob("*.yaml")):
        formula = organ.read(path)
        assert formula.feedstock.n_parents >= 1
        assert formula.maturation.effective_batch > 0

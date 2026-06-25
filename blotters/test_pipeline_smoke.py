from __future__ import annotations

import math

from sillage.maturation.engine import Cellarmaster
from sillage.nose.appraisal import appraise
from sillage.organ.schema import Formula


def test_end_to_end_runs(smoke_formula: Formula) -> None:
    master = Cellarmaster(smoke_formula)
    history = master.fit(steps=4)
    assert len(history) == 4
    assert all(math.isfinite(entry["reward"]) for entry in history)

    report = appraise(master)
    forecast = report["forecast"]
    assert isinstance(forecast, dict)
    assert set(forecast).issuperset({"mae", "crisis_mae", "normal_mae", "qlike", "rmse", "ood_ratio"})
    assert math.isfinite(float(forecast["mae"]))
    assert "diebold" in report and "recovery" in report


def test_assembly_alignment(smoke_formula: Formula) -> None:
    master = Cellarmaster(smoke_formula)
    asm = master.assembly
    n = asm.signals.shape[0]
    assert asm.regimes.shape[0] == n
    assert asm.delta.shape[0] == n
    assert asm.signals.shape[1] == asm.parents.shape[0]
    assert 1 <= asm.parents.shape[0] <= smoke_formula.feedstock.n_parents
    assert asm.train.shape[0] + asm.val.shape[0] + asm.test.shape[0] == n

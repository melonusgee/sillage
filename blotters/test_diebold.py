from __future__ import annotations

import numpy as np

from sillage.chromatograph import diebold_mariano, newey_west, percentile_interval


def test_diebold_flags_better_forecaster() -> None:
    rng = np.random.default_rng(2)
    loss_better = rng.uniform(0.0, 0.2, size=400)
    loss_worse = loss_better + rng.uniform(0.1, 0.3, size=400)
    verdict = diebold_mariano(loss_worse, loss_better)
    assert verdict.statistic > 0
    assert verdict.pvalue < 0.05


def test_newey_west_nonnegative_for_iid() -> None:
    rng = np.random.default_rng(4)
    series = rng.standard_normal(500)
    assert newey_west(series, lag=4) > 0


def test_bootstrap_interval_brackets_mean() -> None:
    rng = np.random.default_rng(6)
    sample = rng.normal(2.0, 0.5, size=300)
    band = percentile_interval(sample, lambda a: float(a.mean()), draws=200, seed=0)
    assert band.low <= band.point <= band.high

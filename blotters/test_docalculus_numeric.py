from __future__ import annotations

import numpy as np

from sillage.organ.schema import Material
from sillage.retort.docalculus import backdoor, intervention
from sillage.retort.structural import fit


def test_backdoor_matches_linear_gaussian() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.standard_normal((n, 3))
    coef = np.array([1.5, -0.8, 0.4])
    realized = np.concatenate([[3.0], 3.0 + x[:-1] @ coef + 0.01 * rng.standard_normal(n - 1)])
    covariates = np.concatenate([x, x[-1:]], axis=0)[:n]
    model = fit(covariates, realized, np.array([0, 1, 2]), Material(bootstrap=8, nonlinear=False))
    np.testing.assert_allclose(model.coef, coef, atol=0.05)

    scores = intervention(model)
    np.testing.assert_allclose(scores, model.coef * model.stds, atol=1e-8)
    np.testing.assert_allclose(scores, coef * model.stds, atol=2e-3)

    high = backdoor(model, 0, model.means[0] + model.stds[0])
    low = backdoor(model, 0, model.means[0])
    assert abs((high - low) - scores[0]) < 1e-6


def test_attribution_ci_brackets_point() -> None:
    rng = np.random.default_rng(3)
    n = 800
    x = rng.standard_normal((n, 2))
    realized = np.concatenate(
        [[2.0], 2.0 + x[:-1] @ np.array([1.0, -1.0]) + 0.1 * rng.standard_normal(n - 1)]
    )
    covariates = np.concatenate([x, x[-1:]], axis=0)[:n]
    from sillage.retort.docalculus import attribute

    model = fit(covariates, realized, np.array([0, 1]), Material(bootstrap=120))
    band = attribute(covariates, realized, model, Material(bootstrap=120), seed=1)
    assert np.all(band.lower <= band.scores + 1e-6)
    assert np.all(band.scores <= band.upper + 1e-6)

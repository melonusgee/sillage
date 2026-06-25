from __future__ import annotations

import numpy as np

from sillage.organ.schema import Feedstock, Material
from sillage.retort.skeleton import distil, weighted_majority


def test_weighted_majority_gates_below_threshold() -> None:
    weights = np.array([[0.1, 0.6, 0.0], [0.1, 0.7, 0.0], [0.05, 0.5, 0.0]])
    prior = weighted_majority(weights, theta=0.5)
    assert prior[0] == 0.0
    assert prior[1] > 0.0
    assert prior.max() <= 1.0 + 1e-9


def test_pruning_drops_independent_candidate() -> None:
    rng = np.random.default_rng(5)
    n = 1500
    true_cols = np.array([2, 7])
    x = rng.standard_normal((n, 12))
    realized = np.concatenate(
        [[3.0], 3.0 + x[:-1, 2] * 1.2 - x[:-1, 7] * 0.9 + 0.05 * rng.standard_normal(n - 1)]
    )
    covariates = np.concatenate([x, x[-1:]], axis=0)[:n]
    agents = np.zeros((3, 12))
    agents[:, true_cols] = 0.8
    agents[:, 4] = 0.7
    skeleton = distil(
        covariates, realized, agents, Material(edge_cutoff=0.3), Feedstock(panel_dim=12, n_parents=4)
    )
    assert set(true_cols.tolist()).issubset(set(skeleton.parents.tolist()))
    assert 4 not in skeleton.parents.tolist()

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sillage.organ.schema import Material
from sillage.retort.structural import Structural, fit


@dataclass(frozen=True)
class Attribution:
    scores: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def intervention(model: Structural) -> np.ndarray:
    return model.coef * model.stds


def backdoor(model: Structural, parent_index: int, level: float) -> float:
    base = model.intercept + float((model.coef * model.means).sum())
    delta = model.coef[parent_index] * (level - model.means[parent_index])
    return base + delta


def attribute(
    covariates: np.ndarray,
    realized: np.ndarray,
    model: Structural,
    material: Material,
    seed: int = 0,
) -> Attribution:
    point = intervention(model)
    rng = np.random.default_rng(seed)
    draws = np.zeros((material.bootstrap, model.parents.shape[0]), dtype=np.float64)
    n = realized.shape[0] - 1
    for b in range(material.bootstrap):
        idx = rng.integers(0, n, size=n)
        boot = fit(
            _resample(covariates, idx),
            _resample_target(realized, idx),
            model.parents,
            material,
        )
        draws[b] = intervention(boot)
    lower = np.percentile(draws, 2.5, axis=0)
    upper = np.percentile(draws, 97.5, axis=0)
    return Attribution(scores=point, lower=lower, upper=upper)


def _resample(covariates: np.ndarray, idx: np.ndarray) -> np.ndarray:
    lagged = covariates[:-1][idx]
    tail = covariates[-1:][np.zeros(1, dtype=np.int64)]
    return np.concatenate([lagged, tail], axis=0)


def _resample_target(realized: np.ndarray, idx: np.ndarray) -> np.ndarray:
    head = realized[:1]
    body = realized[1:][idx]
    return np.concatenate([head, body], axis=0)

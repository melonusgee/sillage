from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sillage.organ.schema import Material


@dataclass(frozen=True)
class Structural:
    parents: np.ndarray
    intercept: float
    coef: np.ndarray
    means: np.ndarray
    stds: np.ndarray


def fit(covariates: np.ndarray, realized: np.ndarray, parents: np.ndarray, material: Material) -> Structural:
    lagged = covariates[:-1][:, parents]
    target = realized[1:]
    design = np.concatenate([np.ones((lagged.shape[0], 1)), lagged], axis=1)
    if material.nonlinear:
        design = np.concatenate([design, lagged**2], axis=1)
    solution, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    intercept = float(solution[0])
    coef = solution[1 : 1 + parents.shape[0]].astype(np.float64)
    return Structural(
        parents=parents,
        intercept=intercept,
        coef=coef,
        means=lagged.mean(axis=0),
        stds=lagged.std(axis=0) + 1e-8,
    )


def refit(covariates: np.ndarray, realized: np.ndarray, model: Structural, material: Material) -> Structural:
    return fit(covariates, realized, model.parents, material)


def signals(covariates: np.ndarray, model: Structural) -> np.ndarray:
    lagged = covariates[:-1][:, model.parents]
    centred = lagged - model.means[None, :]
    return centred * model.coef[None, :]

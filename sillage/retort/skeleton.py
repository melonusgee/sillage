from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sillage.organ.schema import Feedstock, Material


@dataclass(frozen=True)
class Skeleton:
    prior: np.ndarray
    posterior: np.ndarray
    parents: np.ndarray


def weighted_majority(agent_weights: np.ndarray, theta: float) -> np.ndarray:
    consensus = agent_weights.sum(axis=0)
    gated = np.where(consensus >= theta, consensus, 0.0)
    span = gated.max()
    return gated / span if span > 0 else gated


def proposals_for(parents: np.ndarray, panel_dim: int, rng: np.random.Generator) -> np.ndarray:
    weights = np.zeros((3, panel_dim), dtype=np.float64)
    for agent in range(3):
        weights[agent, parents] = rng.uniform(0.55, 0.95, size=parents.shape[0])
        spurious = rng.choice(panel_dim, size=2, replace=False)
        weights[agent, spurious] += rng.uniform(0.05, 0.2, size=2)
    return weights


def distil(
    covariates: np.ndarray,
    realized: np.ndarray,
    agent_weights: np.ndarray,
    material: Material,
    feedstock: Feedstock,
) -> Skeleton:
    lagged = covariates[:-1]
    target = realized[1:]
    prior = weighted_majority(agent_weights, material.theta)
    marginal = _marginal(lagged, target)
    posterior = prior * marginal
    span = posterior.max()
    posterior = posterior / span if span > 0 else posterior
    candidates = np.where(prior >= material.edge_cutoff)[0]
    kept = _prune(lagged, target, candidates, material.partial_alpha)
    ordered = kept[np.argsort(-posterior[kept])]
    parents = np.sort(ordered[: feedstock.n_parents])
    return Skeleton(prior=prior, posterior=posterior, parents=parents)


def _marginal(lagged: np.ndarray, target: np.ndarray) -> np.ndarray:
    centred = lagged - lagged.mean(axis=0)
    y = target - target.mean()
    denom = np.sqrt((centred**2).sum(axis=0) * (y**2).sum()) + 1e-12
    return np.abs((centred * y[:, None]).sum(axis=0) / denom)


def _prune(lagged: np.ndarray, target: np.ndarray, candidates: np.ndarray, alpha: float) -> np.ndarray:
    if candidates.shape[0] == 0:
        return candidates
    n = target.shape[0]
    tests = max(1, candidates.shape[0])
    keep: list[int] = []
    for j in candidates:
        conditioning = [c for c in candidates if c != j]
        r = _partial(lagged[:, j], target, lagged[:, conditioning])
        order = len(conditioning)
        if n - order - 3 <= 0:
            keep.append(int(j))
            continue
        z = 0.5 * math.log((1 + r) / (1 - r + 1e-12) + 1e-12)
        stat = abs(z) * math.sqrt(n - order - 3)
        pval = 2.0 * (1.0 - _phi(stat))
        if pval * tests < alpha:
            keep.append(int(j))
    return np.array(keep, dtype=np.int64)


def _partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    if z.shape[1] == 0:
        return float(np.corrcoef(x, y)[0, 1])
    design = np.concatenate([np.ones((z.shape[0], 1)), z], axis=1)
    beta_x, _, _, _ = np.linalg.lstsq(design, x, rcond=None)
    beta_y, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    rx = x - design @ beta_x
    ry = y - design @ beta_y
    denom = math.sqrt(float((rx**2).sum() * (ry**2).sum())) + 1e-12
    return float((rx * ry).sum() / denom)


def _phi(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))

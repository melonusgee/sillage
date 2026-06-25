from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Interval:
    low: float
    point: float
    high: float


def percentile_interval(
    sample: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    draws: int = 500,
    seed: int = 0,
) -> Interval:
    rng = np.random.default_rng(seed)
    n = sample.shape[0]
    estimates = np.empty(draws, dtype=np.float64)
    for b in range(draws):
        idx = rng.integers(0, n, size=n)
        estimates[b] = statistic(sample[idx])
    return Interval(
        low=float(np.percentile(estimates, 2.5)),
        point=float(statistic(sample)),
        high=float(np.percentile(estimates, 97.5)),
    )


def paired_gap(left: np.ndarray, right: np.ndarray, draws: int = 500, seed: int = 0) -> Interval:
    rng = np.random.default_rng(seed)
    n = left.shape[0]
    gaps = np.empty(draws, dtype=np.float64)
    for b in range(draws):
        idx = rng.integers(0, n, size=n)
        gaps[b] = float(left[idx].mean() - right[idx].mean())
    return Interval(
        low=float(np.percentile(gaps, 2.5)),
        point=float(left.mean() - right.mean()),
        high=float(np.percentile(gaps, 97.5)),
    )

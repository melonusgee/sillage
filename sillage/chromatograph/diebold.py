from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Verdict:
    statistic: float
    pvalue: float


def newey_west(series: np.ndarray, lag: int) -> float:
    centred = series - series.mean()
    gamma0 = float((centred**2).mean())
    total = gamma0
    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1)
        cov = float((centred[k:] * centred[:-k]).mean())
        total += 2.0 * weight * cov
    return total


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int = 1) -> Verdict:
    differential = loss_a - loss_b
    n = differential.shape[0]
    lrv = newey_west(differential, max(0, horizon - 1))
    if lrv <= 0:
        return Verdict(statistic=0.0, pvalue=1.0)
    stat = float(differential.mean() / math.sqrt(lrv / n))
    pvalue = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(stat) / math.sqrt(2.0))))
    return Verdict(statistic=stat, pvalue=pvalue)

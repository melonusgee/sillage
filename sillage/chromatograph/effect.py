from __future__ import annotations

import numpy as np


def cohen_d(left: np.ndarray, right: np.ndarray) -> float:
    nl = left.shape[0]
    nr = right.shape[0]
    pooled = ((nl - 1) * left.var(ddof=1) + (nr - 1) * right.var(ddof=1)) / max(1, nl + nr - 2)
    spread = np.sqrt(pooled) + 1e-12
    return float((left.mean() - right.mean()) / spread)


def power_proxy(effect: float, n: int) -> float:
    return float(1.0 - np.exp(-abs(effect) * np.sqrt(n) / 2.0))

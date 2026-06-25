from __future__ import annotations

import numpy as np


def trustworthiness(epistemic: np.ndarray, aleatoric: np.ndarray) -> np.ndarray:
    denom = epistemic + aleatoric + 1e-12
    return 1.0 - epistemic / denom


def coverage(truth: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    inside = (truth >= lower) & (truth <= upper)
    return float(inside.mean())


def expected_calibration_error(
    truth: np.ndarray, lower: np.ndarray, upper: np.ndarray, bins: int = 10
) -> float:
    width = np.clip(upper - lower, 1e-8, None)
    centred = np.abs(truth - 0.5 * (lower + upper)) / width
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for b in range(bins):
        sel = (centred >= edges[b]) & (centred < edges[b + 1])
        if sel.sum() == 0:
            continue
        nominal = 0.5 * (edges[b] + edges[b + 1])
        empirical = float(sel.mean())
        error += empirical * abs(nominal - empirical)
    return float(error)

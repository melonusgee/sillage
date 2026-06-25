from __future__ import annotations

import numpy as np


def _sets(estimated: np.ndarray, truth: np.ndarray) -> tuple[set[int], set[int]]:
    return {int(x) for x in estimated}, {int(x) for x in truth}


def structural_hamming(estimated: np.ndarray, truth: np.ndarray) -> int:
    est, tru = _sets(estimated, truth)
    return len(est - tru) + len(tru - est)


def true_positive_rate(estimated: np.ndarray, truth: np.ndarray) -> float:
    est, tru = _sets(estimated, truth)
    if not tru:
        return float("nan")
    return len(est & tru) / len(tru)


def false_discovery_rate(estimated: np.ndarray, truth: np.ndarray) -> float:
    est, tru = _sets(estimated, truth)
    if not est:
        return 0.0
    return len(est - tru) / len(est)

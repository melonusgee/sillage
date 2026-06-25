from __future__ import annotations

import numpy as np


def mae(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.abs(prediction - truth).mean())


def rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(((prediction - truth) ** 2).mean()))


def qlike(prediction: np.ndarray, truth: np.ndarray) -> float:
    ratio = truth / np.clip(prediction, 1e-8, None)
    return float((ratio - np.log(np.clip(ratio, 1e-8, None)) - 1.0).mean())


def conditional_mae(prediction: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    return mae(prediction[mask], truth[mask])


def ood_ratio(prediction: np.ndarray, truth: np.ndarray, crisis: np.ndarray) -> float:
    calm = conditional_mae(prediction, truth, ~crisis)
    storm = conditional_mae(prediction, truth, crisis)
    return float(storm / calm) if calm > 0 else float("nan")

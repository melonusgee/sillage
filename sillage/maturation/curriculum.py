from __future__ import annotations

import numpy as np


def emphasis(crisis: np.ndarray, train: np.ndarray, progress: float) -> np.ndarray:
    storm = crisis[train].astype(np.float64)
    calm = 1.0 - storm
    ramp = float(np.clip(progress, 0.0, 1.0))
    weights = calm * (1.0 - 0.5 * ramp) + storm * (0.2 + 0.8 * ramp)
    return weights + 1e-6

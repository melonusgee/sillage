from __future__ import annotations

import numpy as np

from sillage.organ.schema import Feedstock


def indicators(vix: np.ndarray, realized: np.ndarray, cfg: Feedstock) -> np.ndarray:
    length = vix.shape[0]
    out = np.zeros((length, cfg.regime_dim), dtype=np.float64)
    out[:, 0] = (vix - vix.mean()) / (vix.std() + 1e-8)
    slope = np.gradient(realized)
    out[:, 1] = (slope - slope.mean()) / (slope.std() + 1e-8)
    spread = np.clip(vix - cfg.lowvol_vix, 0.0, None)
    out[:, 2] = (spread - spread.mean()) / (spread.std() + 1e-8)
    momentum = _rolling(realized, 20)
    out[:, 3] = (momentum - momentum.mean()) / (momentum.std() + 1e-8)
    diffusion = np.tanh(out[:, 0] + out[:, 2])
    out[:, 4] = diffusion
    return out


def labels(vix: np.ndarray, cfg: Feedstock) -> np.ndarray:
    out = np.zeros(vix.shape[0], dtype=np.int64)
    out[vix >= cfg.lowvol_vix] = 1
    out[vix >= 0.5 * (cfg.lowvol_vix + cfg.crisis_vix)] = 2
    out[vix >= cfg.crisis_vix] = 3
    return out


def crisis_mask(vix: np.ndarray, cfg: Feedstock) -> np.ndarray:
    return vix >= cfg.crisis_vix


def _rolling(values: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros_like(values)
    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    for i in range(values.shape[0]):
        lo = max(0, i - window + 1)
        out[i] = (cumulative[i + 1] - cumulative[lo]) / float(i + 1 - lo)
    return out

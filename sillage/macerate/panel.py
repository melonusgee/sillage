from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from sillage.organ.schema import Feedstock


@dataclass(frozen=True)
class Panel:
    covariates: np.ndarray
    realized: np.ndarray
    vix: np.ndarray
    parents: np.ndarray
    channel_signal: np.ndarray
    regime_weights: np.ndarray


_REGIME_PROFILE = np.array(
    [
        [0.22, 0.45, 0.19, 0.14, 0.00, 0.00, 0.00, 0.00],
        [0.38, 0.31, 0.21, 0.10, 0.00, 0.00, 0.00, 0.00],
        [0.44, 0.26, 0.18, 0.12, 0.00, 0.00, 0.00, 0.00],
        [0.52, 0.18, 0.22, 0.08, 0.00, 0.00, 0.00, 0.00],
    ],
    dtype=np.float64,
)


def _profile(n_parents: int) -> np.ndarray:
    base = _REGIME_PROFILE[:, :n_parents].copy()
    if n_parents > _REGIME_PROFILE.shape[1]:
        extra = np.full((base.shape[0], n_parents - _REGIME_PROFILE.shape[1]), 0.05)
        base = np.concatenate([base, extra], axis=1)
    return base / base.sum(axis=1, keepdims=True)


def synthesize(cfg: Feedstock) -> Panel:
    rng = np.random.default_rng(cfg.synth_seed)
    length = cfg.train_span + cfg.val_span + cfg.test_span
    p = cfg.panel_dim
    k = cfg.n_parents

    drift = rng.standard_normal((length, p)).cumsum(axis=0) * 0.01
    noise = rng.standard_normal((length, p))
    covariates = drift + noise
    covariates = (covariates - covariates.mean(axis=0)) / (covariates.std(axis=0) + 1e-8)

    parents = np.sort(rng.choice(p, size=k, replace=False))
    betas = rng.uniform(0.6, 1.4, size=k) * rng.choice([-1.0, 1.0], size=k)

    vix_latent = 18.0 + 9.0 * np.abs(covariates[:, parents[0]]) + 4.0 * rng.standard_normal(length)
    vix = np.clip(vix_latent, 9.0, 70.0)

    regime = _bucket(vix, cfg.lowvol_vix, cfg.crisis_vix)
    weights = _profile(k)[regime]

    centred = covariates[:, parents] - covariates[:, parents].mean(axis=0)
    channel_signal = centred * betas[None, :]

    mu = 3.2
    realized = mu + cfg.signal * (weights * channel_signal).sum(axis=1)
    realized = realized + 0.05 * rng.standard_normal(length)
    realized = np.clip(realized, 0.2, None)

    return Panel(
        covariates=covariates,
        realized=realized,
        vix=vix,
        parents=parents,
        channel_signal=channel_signal,
        regime_weights=weights,
    )


def _bucket(vix: np.ndarray, low: float, high: float) -> np.ndarray:
    out = np.zeros(vix.shape[0], dtype=np.int64)
    out[vix >= low] = 1
    out[vix >= 0.5 * (low + high)] = 2
    out[vix >= high] = 3
    return out


def from_csv(panel_csv: str, realized_csv: str, cfg: Feedstock) -> Panel:
    frame = pd.read_csv(panel_csv)
    target = pd.read_csv(realized_csv)
    cols: List[str] = [c for c in frame.columns if c.lower() not in {"date", "sasdate"}]
    covariates = frame[cols].to_numpy(dtype=np.float64)
    covariates = (covariates - np.nanmean(covariates, axis=0)) / (np.nanstd(covariates, axis=0) + 1e-8)
    covariates = np.nan_to_num(covariates)
    realized = target.iloc[:, -1].to_numpy(dtype=np.float64)
    vix_col = _locate(frame, ("VIXCLS", "VIX", "vix"))
    vix = frame[vix_col].to_numpy(dtype=np.float64) if vix_col else np.full(len(frame), 18.0)
    parents = np.arange(min(cfg.n_parents, covariates.shape[1]))
    centred = covariates[:, parents] - covariates[:, parents].mean(axis=0)
    return Panel(
        covariates=covariates,
        realized=realized,
        vix=vix,
        parents=parents,
        channel_signal=centred,
        regime_weights=np.zeros((len(frame), parents.shape[0])),
    )


def _locate(frame: pd.DataFrame, names: Tuple[str, ...]) -> Optional[str]:
    for name in names:
        if name in frame.columns:
            return name
    return None


def acquire(cfg: Feedstock) -> Panel:
    if cfg.source == "synthetic":
        return synthesize(cfg)
    if not cfg.panel_csv or not Path(cfg.panel_csv).exists():
        raise FileNotFoundError(cfg.panel_csv)
    return from_csv(cfg.panel_csv, cfg.realized_csv, cfg)

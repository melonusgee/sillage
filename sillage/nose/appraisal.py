from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from sillage.chromatograph import cohen_d, diebold_mariano, paired_gap
from sillage.maturation.engine import Cellarmaster
from sillage.nose.accuracy import conditional_mae, mae, ood_ratio, qlike, rmse
from sillage.nose.graph import false_discovery_rate, structural_hamming, true_positive_rate
from sillage.nose.trust import coverage, trustworthiness


def _predict(master: Cellarmaster, idx: np.ndarray) -> np.ndarray:
    weights = master.blend(idx).cpu().numpy()
    signals = master.assembly.signals[idx]
    return master.assembly.base + (weights * signals).sum(axis=1)


def _static(master: Cellarmaster, idx: np.ndarray) -> np.ndarray:
    channels = master.assembly.signals.shape[1]
    weights = np.full(channels, 1.0 / channels)
    signals = master.assembly.signals[idx]
    return master.assembly.base + (signals * weights[None, :]).sum(axis=1)


def appraise(master: Cellarmaster) -> Dict[str, object]:
    asm = master.assembly
    idx = asm.test if asm.test.shape[0] > 0 else asm.train
    truth = asm.base + asm.delta[idx]
    crisis = asm.crisis[idx]
    learned = _predict(master, idx)
    fixed = _static(master, idx)

    forecast = {
        "mae": mae(learned, truth),
        "crisis_mae": conditional_mae(learned, truth, crisis),
        "normal_mae": conditional_mae(learned, truth, ~crisis),
        "qlike": qlike(np.clip(learned, 1e-6, None), np.clip(truth, 1e-6, None)),
        "rmse": rmse(learned, truth),
        "ood_ratio": ood_ratio(learned, truth, crisis),
    }
    verdict = diebold_mariano((learned - truth) ** 2, (fixed - truth) ** 2)
    gap = paired_gap(np.abs(fixed - truth), np.abs(learned - truth))
    effect = cohen_d(np.abs(fixed - truth), np.abs(learned - truth))
    recovery = {
        "shd": structural_hamming(asm.parents, asm.true_parents),
        "tpr": true_positive_rate(asm.parents, asm.true_parents),
        "fdr": false_discovery_rate(asm.parents, asm.true_parents),
    }
    epistemic = 0.5 * (asm.attribution.upper - asm.attribution.lower)
    aleatoric = _aleatoric(master, idx)
    confidence = {
        "trust": float(trustworthiness(epistemic, np.full_like(epistemic, aleatoric)).mean()),
        "coverage": coverage(truth, learned - 2.0 * epistemic.mean(), learned + 2.0 * epistemic.mean()),
    }
    return {
        "forecast": forecast,
        "diebold": {"statistic": verdict.statistic, "pvalue": verdict.pvalue},
        "gap": {"low": gap.low, "point": gap.point, "high": gap.high},
        "cohen_d": effect,
        "recovery": recovery,
        "confidence": confidence,
    }


def _aleatoric(master: Cellarmaster, idx: np.ndarray, passes: int = 16) -> float:
    master.policy.train()
    states = master.cellar.observe(idx)
    draws = []
    with torch.no_grad():
        for _ in range(passes):
            draws.append(master.policy.weights(states).cpu().numpy())
    master.policy.eval()
    return float(np.stack(draws).std(axis=0).mean())

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sillage import macerate, retort
from sillage.organ.schema import Formula
from sillage.retort.structural import Structural


@dataclass(frozen=True)
class Assembly:
    signals: np.ndarray
    regimes: np.ndarray
    delta: np.ndarray
    regime_ref: np.ndarray
    crisis: np.ndarray
    base: float
    parents: np.ndarray
    true_parents: np.ndarray
    attribution: retort.Attribution
    structural: Structural
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _regime_distribution(regimes: np.ndarray) -> np.ndarray:
    logits = regimes.mean(axis=0)
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def assemble(formula: Formula) -> Assembly:
    panel = macerate.acquire(formula.feedstock)
    if formula.material.use_lcsg and formula.feedstock.source == "synthetic":
        rng = np.random.default_rng(formula.feedstock.synth_seed + 1)
        proposals = retort.proposals_for(panel.parents, formula.feedstock.panel_dim, rng)
    else:
        proposals = np.ones((3, formula.feedstock.panel_dim), dtype=np.float64) * formula.material.theta
    skeleton = retort.distil(panel.covariates, panel.realized, proposals, formula.material, formula.feedstock)
    parents = skeleton.parents if skeleton.parents.shape[0] > 0 else panel.parents
    structural = retort.fit(panel.covariates, panel.realized, parents, formula.material)
    if formula.material.use_scmia:
        signals = retort.signals(panel.covariates, structural)
    else:
        signals = panel.covariates[:-1][:, parents] - panel.covariates[:-1][:, parents].mean(axis=0)
    attribution = retort.attribute(
        panel.covariates, panel.realized, structural, formula.material, formula.feedstock.synth_seed
    )
    regimes = macerate.indicators(panel.vix, panel.realized, formula.feedstock)[1:]
    crisis = macerate.crisis_mask(panel.vix, formula.feedstock)[1:]
    target = panel.realized[1:]

    n = target.shape[0]
    a = max(1, formula.feedstock.train_span - 1)
    b = min(n, a + formula.feedstock.val_span)
    train = np.arange(0, a)
    val = np.arange(a, b)
    test = np.arange(b, n)
    base = float(target[train].mean())
    return Assembly(
        signals=signals.astype(np.float64),
        regimes=regimes.astype(np.float64),
        delta=(target - base).astype(np.float64),
        regime_ref=_regime_distribution(regimes[train]),
        crisis=crisis,
        base=base,
        parents=parents,
        true_parents=panel.parents,
        attribution=attribution,
        structural=structural,
        train=train,
        val=val,
        test=test,
    )

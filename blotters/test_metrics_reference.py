from __future__ import annotations

import math

import numpy as np

from sillage.nose.accuracy import mae, ood_ratio, qlike, rmse
from sillage.nose.graph import false_discovery_rate, structural_hamming, true_positive_rate
from sillage.nose.trust import trustworthiness


def test_accuracy_against_hand_values() -> None:
    pred = np.array([1.0, 2.0, 3.0])
    truth = np.array([1.0, 2.0, 5.0])
    assert mae(pred, truth) == 2.0 / 3.0
    assert rmse(pred, truth) == math.sqrt(4.0 / 3.0)


def test_qlike_zero_at_match() -> None:
    truth = np.array([0.5, 1.0, 2.0])
    assert abs(qlike(truth, truth)) < 1e-12


def test_ood_ratio_known() -> None:
    pred = np.array([1.0, 1.0, 1.0, 1.0])
    truth = np.array([1.5, 2.0, 1.2, 1.2])
    crisis = np.array([True, True, False, False])
    assert abs(ood_ratio(pred, truth, crisis) - (0.75 / 0.2)) < 1e-9


def test_graph_scores() -> None:
    est = np.array([1, 2, 3])
    tru = np.array([2, 3, 4])
    assert structural_hamming(est, tru) == 2
    assert abs(true_positive_rate(est, tru) - 2.0 / 3.0) < 1e-9
    assert abs(false_discovery_rate(est, tru) - 1.0 / 3.0) < 1e-9


def test_trust_monotone() -> None:
    low = trustworthiness(np.array([0.1]), np.array([0.9]))
    high = trustworthiness(np.array([0.9]), np.array([0.1]))
    assert low[0] > high[0]

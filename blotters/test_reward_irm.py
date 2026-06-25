from __future__ import annotations

import torch

from sillage.fixative import divergence, environment_penalty, shaped


def test_reward_peaks_at_truth() -> None:
    delta = torch.tensor([1.0, -0.5])
    perfect = shaped(delta, delta, torch.ones(2, 3), torch.ones(2, 3), penalty=0.1)
    worse = shaped(delta, delta + 0.5, torch.ones(2, 3), torch.ones(2, 3), penalty=0.1)
    assert torch.all(perfect >= worse)


def test_divergence_zero_for_equal() -> None:
    p = torch.tensor([[0.2, 0.3, 0.5]])
    assert torch.allclose(divergence(p, p), torch.zeros(1), atol=1e-6)


def test_irm_penalty_vanishes_at_optimum() -> None:
    target = torch.tensor([1.0, 2.0, 3.0])
    aligned = environment_penalty(target.clone(), target).detach()
    misaligned = environment_penalty(0.2 * target, target).detach()
    assert float(aligned) < float(misaligned)

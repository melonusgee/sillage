from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sillage.organ.schema import Feedstock


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def temporal(cfg: Feedstock) -> Split:
    total = cfg.train_span + cfg.val_span + cfg.test_span
    idx = np.arange(total)
    a = cfg.train_span
    b = cfg.train_span + cfg.val_span
    return Split(train=idx[:a], val=idx[a:b], test=idx[b:])


def walk_forward(cfg: Feedstock, folds: int) -> list[Split]:
    total = cfg.train_span + cfg.val_span + cfg.test_span
    block = max(1, cfg.test_span)
    out: list[Split] = []
    start = cfg.train_span
    for _ in range(folds):
        if start + block > total:
            break
        train = np.arange(0, start)
        val = np.arange(max(0, start - cfg.val_span), start)
        test = np.arange(start, start + block)
        out.append(Split(train=train, val=val, test=test))
        start += block
    return out

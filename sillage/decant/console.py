from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from sillage import organ
from sillage.maturation.engine import Cellarmaster
from sillage.nose.appraisal import appraise
from sillage.retort.policy import Perfumer
from sillage.still.logs import channel

_LOG = channel("decant")


class _Head(nn.Module):
    def __init__(self, policy: Perfumer) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.policy.weights(state)


class Atomiser:
    def compound(self, config: str, out: str = "cellar.pt", steps: Optional[int] = None) -> None:
        formula = organ.read(config)
        master = Cellarmaster(formula)
        history = master.fit(steps)
        reward = history[-1]["reward"] if history else 0.0
        master.save(Path(out), len(history), reward)
        _LOG.info("compounded %s reward=%.5f", out, reward)

    def appraise(self, config: str, ckpt: Optional[str] = None, steps: Optional[int] = None) -> None:
        formula = organ.read(config)
        master = Cellarmaster(formula)
        if ckpt:
            master.load(Path(ckpt))
        else:
            master.fit(steps)
        print(json.dumps(appraise(master), indent=2))

    def waft(self, config: str, ckpt: str, day: int = 0) -> None:
        formula = organ.read(config)
        master = Cellarmaster(formula)
        master.load(Path(ckpt))
        import numpy as np

        weights = master.blend(np.array([day], dtype=np.int64)).cpu().numpy().tolist()
        print(json.dumps({"day": day, "weights": weights[0]}))

    def bottle(self, config: str, ckpt: str, out: str = "policy.onnx") -> None:
        formula = organ.read(config)
        master = Cellarmaster(formula)
        master.load(Path(ckpt))
        head = _Head(master.policy).eval()
        dim = master.cellar.channels + formula.feedstock.regime_dim
        sample = torch.zeros(1, dim)
        import inspect

        extra = {}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            extra["dynamo"] = False
        torch.onnx.export(
            head,
            (sample,),
            out,
            input_names=["state"],
            output_names=["weights"],
            opset_version=14,
            dynamic_axes={"state": {0: "batch"}, "weights": {0: "batch"}},
            **extra,
        )
        _LOG.info("bottled %s", out)


def main() -> None:
    import fire

    fire.Fire(Atomiser)


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
from typing import Union

import draccus

from sillage.organ.schema import Feedstock, Formula, Material, Maturation

__all__ = ["Feedstock", "Formula", "Material", "Maturation", "read", "render"]


def read(path: Union[str, Path]) -> Formula:
    with open(path, encoding="utf-8") as handle:
        return draccus.load(Formula, handle)


def render(formula: Formula) -> str:
    return str(draccus.dump(formula))

from __future__ import annotations

from pathlib import Path

import pytest

from sillage import organ
from sillage.organ.schema import Formula

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def smoke_formula() -> Formula:
    return organ.read(ROOT / "formulary" / "batch" / "_smoke.yaml")


@pytest.fixture()
def main_path() -> Path:
    return ROOT / "formulary" / "batch" / "main.yaml"

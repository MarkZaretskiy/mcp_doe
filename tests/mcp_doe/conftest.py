from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

import jax

jax.config.update("jax_platform_name", "cpu")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
FIXTURES = ROOT / "tests" / "fixtures"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def conditions_fixture() -> Dict[str, Dict[str, float]]:
    path = FIXTURES / "conditions_example.json"
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


@pytest.fixture
def measurements_fixture() -> Dict[str, Dict[str, Any]]:
    path = FIXTURES / "measurements_example.json"
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)

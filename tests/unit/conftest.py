"""Fixtures shared by the unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from coordinator_fakes import SCENARIO

from cloud_boot.scenario import LoadedScenario, load_scenario


@pytest.fixture
def scenario(tmp_path: Path) -> LoadedScenario:
    path = tmp_path / "basic-boot.yaml"
    path.write_text(SCENARIO)
    return load_scenario(path)

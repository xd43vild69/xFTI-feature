"""Suite-wide isolation from the developer's own machine.

`resolve_model_dir` consults the persisted `data/hub_config.json` and the model-root
environment variables before falling back to the training runtime. Left alone, the tests
read whatever the developer saved there (e.g. a model folder on an external drive), so
results flipped with which disks happened to be mounted. Point every test at an empty
settings file and clear the overrides; tests that need a setting write their own.
"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_hub_settings(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path_factory.mktemp("hub_settings") / "hub_config.json"
    monkeypatch.setenv("FTI_CONFIG_PATH", str(empty))
    for var in ("FTI_LTX23_ROOT", "FTI_KREA2_ROOT", "FTI_MODEL_ROOT"):
        monkeypatch.delenv(var, raising=False)

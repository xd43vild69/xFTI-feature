"""Tests for the torch-free parts of the LTX 2.3 timestep schedule."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))

from ltx23.config import load_config
from ltx23.timesteps import shifted_logit_normal_mu


def test_mu_matches_official_anchors() -> None:
    assert shifted_logit_normal_mu(1024) == pytest.approx(0.95)
    assert shifted_logit_normal_mu(4096) == pytest.approx(2.05)
    assert shifted_logit_normal_mu(8192) == pytest.approx(3.5167, abs=1e-3)


def test_mu_for_a_512x320x49_clip() -> None:
    tokens = (512 // 32) * (320 // 32) * ((49 - 1) // 8 + 1)
    assert tokens == 1120
    assert shifted_logit_normal_mu(tokens) == pytest.approx(0.9844, abs=1e-3)


def test_default_sampler_is_shifted_logit_normal(tmp_path: Path) -> None:
    cfg = load_config(settings_path=str(tmp_path / "none.json"), project_root=str(tmp_path))
    assert cfg.timestep_sampling == "shifted_logit_normal"

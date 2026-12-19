"""Preflight of a remote run: everything that can be known before a pod exists.

Levels run in order and stop at the first one with a failure, so a wrong path is reported
before any credential is used on the network. Nothing here has a cost.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from feature_pipeline.application.training_service import LTX23TrainingConfig
from feature_pipeline.domain.preflight import Check, PreflightReport, fail, ok, warn
from feature_pipeline.domain.remote_config import RemoteRunConfig, find_secrets
from feature_pipeline.infrastructure import remote_checks as rc

SMOKE_MAX_STEPS = 200


class ConfigLoadError(Exception):
    """The file cannot be read or is not a valid remote-run config."""


def load_config(path: Path) -> RemoteRunConfig:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigLoadError(f"cannot read {path}: {e.strerror or e}") from e
    # Checked on the raw text, before parsing, so a pasted key never reaches a model or a log.
    found = find_secrets(text)
    if found:
        raise ConfigLoadError(
            f"the config contains what looks like a secret ({', '.join(found)}); "
            "remove it and reference it by environment variable or file path instead"
        )
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigLoadError(f"{path} is not valid TOML: {e}") from e
    try:
        return RemoteRunConfig.model_validate(data)
    except ValidationError as e:
        lines = [f"  {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise ConfigLoadError("invalid config:\n" + "\n".join(lines)) from e


def check_training(config: RemoteRunConfig) -> list[Check]:
    """The [training] table must be a valid LTX 2.3 config, and fit the remote GPU."""
    try:
        training = LTX23TrainingConfig.model_validate(config.training)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
        return [fail("training.config", "config", f"[training] is not a valid LTX 2.3 config: {problems}")]

    out = [ok("training.config", "config", "[training] is a valid LTX 2.3 config")]
    if not config.safety.allow_low_vram_flags:
        # Both default to True (they exist for the 12 GB card), so an omitted key fails too.
        flags = [n for n in ("low_vram_12gb", "activation_offload") if getattr(training, n)]
        if flags:
            out.append(fail("training.vram_flags", "config",
                            f"{', '.join(flags)} is on; those are for the local 12 GB card",
                            "set them to false in [training] (the remote GPU has 32 GB), "
                            "or set safety.allow_low_vram_flags = true on purpose"))
    if config.run.mode == "smoke" and training.total_steps > SMOKE_MAX_STEPS:
        out.append(fail("training.smoke_steps", "config",
                        f"mode is 'smoke' but total_steps is {training.total_steps}",
                        f"use at most {SMOKE_MAX_STEPS} steps, or set run.mode = \"full\""))
    if config.run.mode == "smoke":
        out.append(warn("run.smoke_data", "config", "smoke mode: the dataset must contain no real data",
                        "use synthetic or public images for this run"))
    return out


def run_preflight(
    config: RemoteRunConfig,
    *,
    offline: bool = False,
    env: Mapping[str, str] | None = None,
    http: rc.HttpGet = rc.urllib_get,
    needs_runpod: bool = True,
) -> PreflightReport:
    """`needs_runpod=False` is for a pod the user created: no RunPod key is used, so none is required."""
    environment = dict(os.environ if env is None else env)
    report = PreflightReport()

    report.extend(check_training(config))
    if not report.ok:
        return report

    report.extend(rc.check_dataset(config))
    report.extend(rc.check_output_dir(config))
    report.extend(rc.check_keys(config))
    report.extend(rc.check_environment(config, environment, needs_runpod=needs_runpod))
    report.extend(rc.check_tools())
    report.extend(rc.check_audit_log(config))
    if not report.ok or offline:
        return report

    report.extend(rc.check_huggingface(config, environment, http))
    if needs_runpod:
        report.extend(rc.check_runpod(config, environment, http))
    return report

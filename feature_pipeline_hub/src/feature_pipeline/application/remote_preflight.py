"""Preflight of a remote run: everything that can be known before a pod exists.

Levels run in order and stop at the first one with a failure, so a wrong path is reported
before any credential is used on the network. Nothing here has a cost.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from feature_pipeline.application.training_service import LTX23TrainingConfig, TrainingConfig
from feature_pipeline.domain.preflight import Check, PreflightReport, fail, ok, warn
from feature_pipeline.domain.remote_config import RemoteRunConfig, find_secrets
from feature_pipeline.infrastructure import remote_checks as rc

SMOKE_MAX_STEPS = 200
_MODEL_LABEL = {"ltx23": "LTX 2.3", "krea2": "Krea 2"}
# The flags that exist only to fit the local 12 GB card, per trainer. Each defaults to True.
_LOW_VRAM_FLAGS = {"ltx23": ("low_vram_12gb", "activation_offload"), "krea2": ("activation_offload",)}


def training_config(config: RemoteRunConfig) -> LTX23TrainingConfig | TrainingConfig:
    """The [training] table, validated against the run's model's own config class."""
    if config.run.model == "krea2":
        return TrainingConfig.model_validate(config.training)
    return LTX23TrainingConfig.model_validate(config.training)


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
    """The [training] table must be a valid config for the run's model, and fit the remote GPU."""
    label = _MODEL_LABEL[config.run.model]
    try:
        training = training_config(config)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
        return [fail("training.config", "config", f"[training] is not a valid {label} config: {problems}")]

    # Both config classes ignore keys they do not know, so a key meant for the other trainer (or a
    # typo) would be dropped without a word and the run would train on the default instead.
    known = set(type(training).model_fields)
    unknown = sorted(set(config.training) - known)
    if unknown:
        return [fail("training.config", "config",
                     f"[training] has keys a {label} run does not use: {', '.join(unknown)}",
                     "remove them, or check run.model")]
    out = [ok("training.config", "config", f"[training] is a valid {label} config")]
    if not config.safety.allow_low_vram_flags:
        # They default to True (they exist for the 12 GB card), so an omitted key fails too.
        flags = [n for n in _LOW_VRAM_FLAGS[config.run.model] if getattr(training, n)]
        if flags:
            out.append(fail("training.vram_flags", "config",
                            f"{', '.join(flags)} is on; those are for the local 12 GB card",
                            "set them to false in [training] (the remote GPU has 32 GB), "
                            "or set safety.allow_low_vram_flags = true on purpose"))
    if isinstance(training, LTX23TrainingConfig) and training.lora_only_attn and not config.run.resume_from:
        out.append(fail("training.ff", "config", "lora_only_attn is true, so the FF layers would not be trained",
                        "remove it or set it to false; true is only for continuing an attention-only LoRA"))
    if config.run.mode == "smoke" and training.total_steps > SMOKE_MAX_STEPS:
        out.append(fail("training.smoke_steps", "config",
                        f"mode is 'smoke' but total_steps is {training.total_steps}",
                        f"use at most {SMOKE_MAX_STEPS} steps, or set run.mode = \"full\""))
    if config.run.mode == "smoke":
        out.append(warn("run.smoke_data", "config", "smoke mode: the dataset must contain no real data",
                        "use synthetic or public images for this run"))
    return out


def check_resume(config: RemoteRunConfig) -> list[Check]:
    """A resume that cannot work must fail here: the trainer restarts at step 0 on a rank mismatch."""
    if not config.run.resume_from:
        return []
    root = Path(config.run.resume_from).expanduser()
    needed = ("current_step.txt", "optimizer.pt", "resume_checkpoint/adapter_model.safetensors",
              "resume_checkpoint/adapter_config.json")
    missing = [n for n in needed if not (root / n).is_file()]
    if not root.is_dir() or missing:
        return [fail("resume.files", "config", f"{root} is not a complete resume state"
                     + (f" (missing: {', '.join(missing)})" if root.is_dir() else ""),
                     "point resume_from at the `<run>.resume` folder an earlier run saved")]
    if config.run.stop_after != "full":
        return [fail("resume.stop_after", "config", "resume_from needs stop_after = \"full\"",
                     "a run that stops after the pre-cache never trains")]
    try:
        step = int((root / "current_step.txt").read_text(encoding="utf-8").strip())
        adapter = json.loads((root / "resume_checkpoint/adapter_config.json").read_text(encoding="utf-8"))
        saved_rank = int(adapter["r"])
        training = training_config(config)
    except (ValueError, KeyError, TypeError, ValidationError) as e:
        return [fail("resume.read", "config", f"the resume state cannot be read ({type(e).__name__})")]
    out: list[Check] = []
    if training.total_steps <= step:
        out.append(fail("resume.steps", "config",
                        f"the saved state is at step {step} but total_steps is {training.total_steps}",
                        "raise total_steps above the step it stopped at"))
    if saved_rank != training.lora_rank:
        out.append(fail("resume.rank", "config",
                        f"the saved adapter has rank {saved_rank} but [training] lora_rank is {training.lora_rank}",
                        "use the same rank: the trainer would silently start from step 0 instead"))
    targets = adapter.get("target_modules")
    if isinstance(training, LTX23TrainingConfig) and isinstance(targets, list) and targets:
        # PEFT stores the shortest unambiguous suffixes, e.g. "attn1.to_q", "ff.net.2".
        saved_only_attn = all(any(part.startswith("attn") for part in str(t).split(".")) for t in targets)
        if saved_only_attn != training.lora_only_attn:
            out.append(fail("resume.targets", "config",
                            f"the saved adapter was trained on {'attention only' if saved_only_attn else 'attention + FF'} "
                            "but [training] lora_only_attn says otherwise",
                            f"set lora_only_attn = {str(saved_only_attn).lower()} to continue it"))
    if not out:
        out.append(ok("resume.state", "config", f"resumes from step {step} to {training.total_steps}"))
        out.append(warn("resume.schedule", "config",
                        "the cosine LR schedule is recomputed for the new total_steps, so the rate at the resume "
                        "point is higher than where the earlier run ended"))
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
    report.extend(check_resume(config))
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

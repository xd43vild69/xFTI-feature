"""First-time setup for a remote run: asks for what is missing and writes the config.

The questions go through an injected `Prompter` and key generation through an injected
runner, so the whole flow is testable without a terminal or `age` installed. What is
written is the same TOML `load_config` reads, and it never contains a secret: key
material stays in its own file, and credentials are only named by environment variable.

Most answers have a default so the common case is quick: the folders and keys are
remembered in a per-user file (`~/.xfti/defaults.toml`, outside the repository, paths only),
and everything else is a constant below. `advanced` asks for all of it again.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tomllib
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from feature_pipeline.domain.remote_config import (
    CryptoSection,
    DatasetSection,
    RemoteRunConfig,
    RunpodSection,
    RunSection,
)
from feature_pipeline.infrastructure.remote_package import run_keygen

Runner = Callable[..., "subprocess.CompletedProcess[str]"]
SMOKE_STEPS = 50
FULL_STEPS = 2500

# The [training] section `init` writes for the 5090 (32 GB). Unlike the 12 GB local defaults it
# trains attention + FF at rank 64, at 1024^2 (target_area also sets the pre-cache, so a smoke
# run builds the cache a full run would use). LR 1e-4 is what Lightricks' trainer configs use;
# 2e-4 was above every published character recipe found, on top of twice their rank.
# Gradient checkpointing must stay on: counting the tensors autograd keeps for one real block
# (1024 tokens, rank 64, attention + FF, on CPU) gives ~0.62 GB, ~30 GB over the 48 blocks, before
# the base model. With it on the estimate is ~15 GB; not yet measured on a pod. Offload stays off:
# on 32 GB it only costs speed. Loss weighting stays off: it makes the loss incomparable with
# earlier runs. Change it here.
REMOTE_TRAINING: dict[str, object] = {
    "target_area": 1024 * 1024,
    "lora_only_attn": False,
    "lora_rank": 64,
    "lora_alpha": 64,
    "lr": 1e-4,
    "lr_schedule": "constant_with_warmup",
    "warmup_steps": 100,
    "grad_accum_steps": 1,
    "save_every": 250,
    "use_loss_weighting": False,
    "caption_dropout_prob": 0.05,
    "weight_decay": 0.0,
    "low_vram_12gb": False,
    "activation_offload": False,
    "gradient_checkpointing": True,
}

# The same for Krea 2 (TrainingConfig). 1280^2 is the largest area the pre-cache produces
# (precache_worker's max_side is 1280), and on 32 GB it needs neither activation offload nor
# ffn_chunks, which exist to fit 12 GB. Gradient checkpointing stays on: it is the path every Krea 2
# measurement was taken on, and nothing about the memory of a 1280^2 run without it has been measured.
# Rank 64 on attention + FF is more than the local 48 because the VRAM allows it. Not yet run on a pod.
REMOTE_TRAINING_KREA2: dict[str, object] = {
    "target_area": 1280 * 1280,
    "lora_rank": 64,
    "lora_alpha": 64,
    "lora_target": "attn+ff",
    "lr": 1e-4,
    "lr_scheduler": "cosine",
    "save_every": 250,
    "optimizer": "adamw8bit_paged",
    "gradient_checkpointing": True,
    "activation_offload": False,
}
TEMPLATES: dict[str, dict[str, object]] = {"ltx23": REMOTE_TRAINING, "krea2": REMOTE_TRAINING_KREA2}
FULL_STEPS_BY_MODEL = {"ltx23": FULL_STEPS, "krea2": 2000}

# What `init` assumes unless told otherwise. Change a value here, not in the questions.
DEFAULT_IMAGE = "runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404"  # the one tested on a pod (2026-12-18)
DEFAULT_HOURS = 8.0
DEFAULT_PRICE = {"smoke": 0.50, "full": 1.50}  # provisional caps per hour; the real GPU's price decides
DEFAULT_AGE_KEY = "~/.age/key.txt"
DEFAULT_SSH_KEYS = ("~/.ssh/id_ed25519", "~/.ssh/id_runpod")
DEFAULT_API_ENV = "RUNPOD_API_KEY"
DEFAULT_HF_ENV = "HF_TOKEN"
# A smoke run validates network, environment and encryption: it stops after the pre-cache, so it needs
# less disk. A full run trains.
SMOKE_DISK_GB = 100
FULL_DISK_GB = 200
DEFAULTS_FILE = Path("~/.xfti/defaults.toml").expanduser()
_REMEMBERED = ("dataset_dir", "output_dir", "age_identity", "ssh_key")


class Prompter(Protocol):
    def ask(self, question: str, default: str = "") -> str: ...
    def confirm(self, question: str, default: bool = False) -> bool: ...
    def say(self, text: str) -> None: ...


class ConsolePrompter:
    def ask(self, question: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        return input(f"{question}{suffix}: ").strip() or default

    def confirm(self, question: str, default: bool = False) -> bool:
        hint = "Y/n" if default else "y/N"
        answer = input(f"{question} ({hint}): ").strip().lower()
        return default if not answer else answer in ("y", "yes", "s", "si", "sí")

    def say(self, text: str) -> None:
        print(text)


class InitAborted(Exception):
    """The user declined a step the setup cannot continue without."""


def _ask_valid(p: Prompter, question: str, default: str, check: Callable[[str], object]) -> str:
    while True:
        value = p.ask(question, default)
        try:
            check(value)
        except (ValueError, ValidationError) as e:
            p.say(f"  not valid: {_first_message(e)}")
            continue
        return value


def _first_message(e: Exception) -> str:
    if isinstance(e, ValidationError):
        return str(e.errors()[0]["msg"])
    return str(e)


def _ask_existing_dir(p: Prompter, question: str, default: str, *, offer_create: bool) -> str:
    while True:
        value = p.ask(question, default)
        path = Path(value).expanduser()
        if path.is_dir():
            return value
        if offer_create and p.confirm(f"{path} does not exist. Create it?", default=False):
            path.mkdir(parents=True)
            return value
        p.say(f"  folder not found: {path}")


def _remembered_dir(p: Prompter, label: str, question: str, candidate: str, *, offer_create: bool,
                    always_ask: bool) -> str:
    """The remembered folder when it still exists; otherwise the question, with it as the default."""
    if candidate and not always_ask and Path(candidate).expanduser().is_dir():
        p.say(f"  {label}: {candidate}")
        return candidate
    return _ask_existing_dir(p, question, candidate, offer_create=offer_create)


def derive_recipient(identity: Path, run: Runner = subprocess.run) -> str:
    """The public key of an age identity file, via `age-keygen -y`."""
    done = run(["age-keygen", "-y", str(identity)], capture_output=True, text=True, check=False)
    if done.returncode != 0 or not done.stdout.strip():
        raise ValueError(f"age-keygen could not read {identity}")
    return str(done.stdout.strip().splitlines()[-1])


def _ask_age_identity(
    p: Prompter, default: str, which: Callable[[str], str | None], run: Runner
) -> tuple[str, str]:
    """(identity path, recipient). Offers to generate the key when the file is missing."""
    while True:
        value = p.ask("Path of your age PRIVATE key file", default)
        path = Path(value).expanduser()
        if not path.is_file():
            if not which("age-keygen"):
                p.say("  that file does not exist and age-keygen is not installed (https://github.com/FiloSottile/age)")
                continue
            if not p.confirm(f"{path} does not exist. Generate a new age key there?", default=False):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            done = run_keygen(run, "-o", str(path))
            if done.returncode != 0:
                raise InitAborted("age-keygen failed")
            path.chmod(0o600)
            p.say("  Key created. Back it up somewhere safe and offline: without it no LoRA can be decrypted.")
        try:
            recipient = derive_recipient(path, run)
            CryptoSection(age_identity=value, age_recipient=recipient)  # fail here, not at validate
            return value, recipient
        except (ValueError, ValidationError) as e:
            p.say(f"  {_first_message(e)}")


def _age_identity(p: Prompter, default: str, which: Callable[[str], str | None], run: Runner,
                  *, ask_always: bool) -> tuple[str, str]:
    """Use the key that is already there without asking; ask only when it is missing or unusable."""
    if not ask_always and Path(default).expanduser().is_file():
        try:
            recipient = derive_recipient(Path(default).expanduser(), run)
            CryptoSection(age_identity=default, age_recipient=recipient)
            p.say(f"  age key: {default}")
            return default, recipient
        except (ValueError, ValidationError) as e:
            p.say(f"  {default} cannot be used: {_first_message(e)}")
    return _ask_age_identity(p, default, which, run)


def _pick_ssh_key(saved: dict[str, str], fallbacks: tuple[str, ...]) -> str | None:
    for candidate in (saved.get("ssh_key"), *fallbacks):
        if candidate and Path(candidate).expanduser().is_file():
            return candidate
    return None


# ── Remembered answers ───────────────────────────────────────────────────────


def load_defaults(path: Path | None) -> dict[str, str]:
    """What an earlier `init` remembered. Anything unreadable counts as nothing remembered."""
    if path is None or not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if k in _REMEMBERED and isinstance(v, str) and v}


def save_defaults(path: Path, values: dict[str, str]) -> None:
    """Paths only, never a secret. The folder is created private; an existing one keeps its mode."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    body = "\n".join(f"{k} = {json.dumps(v)}" for k, v in values.items() if k in _REMEMBERED and v)
    path.write_text(body + "\n", encoding="utf-8")
    if os.name == "posix":
        path.chmod(0o600)


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v), ensure_ascii=False)


def render_config(config: RemoteRunConfig) -> str:
    """TOML text of a config, section by section, in the order a person reads it."""
    data = config.model_dump()
    training = data.pop("training")
    parts = []
    for section, values in {**data, "training": training}.items():
        body = "\n".join(f"{k} = {_toml_value(v)}" for k, v in values.items())
        parts.append(f"[{section}]\n{body}\n")
    return "\n".join(parts)


def run_init(
    prompter: Prompter,
    out_path: Path,
    *,
    which: Callable[[str], str | None] | None = None,
    run: Runner | None = None,
    defaults_path: Path | None = None,
    advanced: bool = False,
    full: bool = False,
    dataset: str | None = None,
    output: str | None = None,
    now: Callable[[], datetime] | None = None,
    ssh_fallbacks: tuple[str, ...] = DEFAULT_SSH_KEYS,
    age_key_default: str = DEFAULT_AGE_KEY,
    model: str = "ltx23",
) -> RemoteRunConfig:
    """Write `out_path`. `defaults_path=None` neither reads nor writes remembered answers.

    `model` picks the trainer ("ltx23" or "krea2") and with it the [training] template and repos."""
    if model not in TEMPLATES:
        raise InitAborted(f"unknown model '{model}' (use one of: {', '.join(TEMPLATES)})")
    which = which or shutil.which
    run = run or subprocess.run
    p = prompter

    if out_path.exists() and not p.confirm(f"{out_path} already exists. Overwrite it?", default=False):
        raise InitAborted("kept the existing file")

    p.say("Nothing is created in RunPod by this setup, and no secret is written to the file.\n")
    saved = load_defaults(defaults_path)
    stamp = (now or datetime.now)().strftime("%Y%m%d-%H%M")
    mode = "full" if full else "smoke"
    name = f"run-{stamp}"  # unique, so a second run never collides with the first one's result folder
    if advanced:
        name = _ask_valid(p, "Name for this run", name, lambda v: RunSection(name=v))
        mode = _ask_valid(p, "Mode: smoke (short test, no real data) or full", mode,
                          lambda v: RunSection(name=name, mode=v))  # type: ignore[arg-type]
    else:
        p.say(f"  run: {name} ({mode})")

    dataset_dir = _remembered_dir(p, "images", "Folder with images and their .txt captions",
                                  dataset or saved.get("dataset_dir", ""), offer_create=False,
                                  always_ask=advanced)
    output_dir = _remembered_dir(p, "output", "Folder where the LoRA will be saved",
                                 output or saved.get("output_dir", ""), offer_create=True,
                                 always_ask=advanced)
    identity, recipient = _age_identity(p, saved.get("age_identity") or age_key_default, which, run,
                                        ask_always=advanced)

    ssh_key = None if advanced else _pick_ssh_key(saved, ssh_fallbacks)
    if ssh_key:
        p.say(f"  ssh key: {ssh_key}")
    else:
        ssh_key = p.ask("Path of your SSH private key for RunPod",
                        _pick_ssh_key(saved, ssh_fallbacks) or (ssh_fallbacks[-1] if ssh_fallbacks else "~/.ssh/id_runpod"))
        if not Path(ssh_key).expanduser().is_file() and which("ssh-keygen") and p.confirm(
            f"{ssh_key} does not exist. Generate one now (ssh-keygen will ask for a passphrase)?", default=False
        ):
            Path(ssh_key).expanduser().parent.mkdir(parents=True, exist_ok=True)
            run(["ssh-keygen", "-t", "ed25519", "-f", str(Path(ssh_key).expanduser())], check=False)
            p.say("  Register the matching .pub file in your RunPod account.")

    image, price, hours = DEFAULT_IMAGE, DEFAULT_PRICE[mode], DEFAULT_HOURS
    api_env, hf_env = DEFAULT_API_ENV, DEFAULT_HF_ENV
    if advanced:
        image = _ask_valid(p, "Docker image with a pinned tag (e.g. registry/xfti:1.0.0)", image,
                           lambda v: RunpodSection(max_price_per_hour=1, image=v))
        price = float(_ask_valid(p, "Maximum price per hour (USD)", f"{price:.2f}", lambda v: RunpodSection(
            max_price_per_hour=float(v), image=image)))
        hours = float(_ask_valid(p, "Maximum runtime in hours", f"{hours:g}", lambda v: RunpodSection(
            max_price_per_hour=price, image=image, max_runtime_hours=float(v))))
        api_env = _ask_valid(p, "Environment variable that holds the RunPod API key (its NAME)", api_env,
                             lambda v: RunpodSection(max_price_per_hour=price, image=image, api_key_env=v))
        hf_env = p.ask("Environment variable that holds the read-only HF token (its NAME)", hf_env)

    smoke = mode == "smoke"
    config = RemoteRunConfig.model_validate({
        "run": {"name": name, "model": model, "mode": mode, "stop_after": "precache" if smoke else "full"},
        "dataset": DatasetSection(path=dataset_dir).model_dump(),
        "output": {"dir": output_dir},
        "crypto": {"age_identity": identity, "age_recipient": recipient},
        "runpod": {"max_price_per_hour": price, "max_runtime_hours": hours, "image": image,
                   "api_key_env": api_env, "container_disk_gb": SMOKE_DISK_GB if smoke else FULL_DISK_GB},
        "ssh": {"private_key": ssh_key},
        "huggingface": {"token_env": hf_env},
        "training": {"total_steps": SMOKE_STEPS if smoke else FULL_STEPS_BY_MODEL[model], **TEMPLATES[model]},
    })
    out_path.write_text(render_config(config), encoding="utf-8")
    if os.name == "posix":
        out_path.chmod(0o600)
    if defaults_path is not None:
        save_defaults(defaults_path, {"dataset_dir": dataset_dir, "output_dir": output_dir,
                                      "age_identity": identity, "ssh_key": ssh_key})
    p.say(f"\nWrote {out_path}")
    if smoke:
        p.say("  smoke run: it stops after the pre-cache (network, environment and encryption are checked; "
              "nothing is trained). Use --full for a real run.")
    return config

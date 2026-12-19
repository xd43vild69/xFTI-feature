"""First-time setup for a remote run: asks for what is missing and writes the config.

The questions go through an injected `Prompter` and key generation through an injected
runner, so the whole flow is testable without a terminal or `age` installed. What is
written is the same TOML `load_config` reads, and it never contains a secret: key
material stays in its own file, and credentials are only named by environment variable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from feature_pipeline.infrastructure.remote_package import run_keygen
from feature_pipeline.domain.remote_config import (
    CryptoSection,
    DatasetSection,
    RemoteRunConfig,
    RunpodSection,
    RunSection,
)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]
SMOKE_STEPS = 50
FULL_STEPS = 2000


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
            return value, derive_recipient(path, run)
        except ValueError as e:
            p.say(f"  {e}")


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
) -> RemoteRunConfig:
    which = which or shutil.which
    run = run or subprocess.run
    p = prompter

    if out_path.exists() and not p.confirm(f"{out_path} already exists. Overwrite it?", default=False):
        raise InitAborted("kept the existing file")

    p.say("Nothing is created in RunPod by this setup, and no secret is written to the file.\n")
    name = _ask_valid(p, "Name for this run", "run-001", lambda v: RunSection(name=v))
    mode = _ask_valid(p, "Mode: smoke (short test, no real data) or full", "smoke",
                      lambda v: RunSection(name=name, mode=v))  # type: ignore[arg-type]

    dataset = _ask_existing_dir(p, "Folder with images and their .txt captions", "", offer_create=False)
    output = _ask_existing_dir(p, "Folder where the LoRA will be saved", "", offer_create=True)
    identity, recipient = _ask_age_identity(p, "~/.age/key.txt", which, run)
    CryptoSection(age_identity=identity, age_recipient=recipient)  # fail here, not at validate

    ssh_key = p.ask("Path of your SSH private key for RunPod", "~/.ssh/id_runpod")
    if not Path(ssh_key).expanduser().is_file() and which("ssh-keygen") and p.confirm(
        f"{ssh_key} does not exist. Generate one now (ssh-keygen will ask for a passphrase)?", default=False
    ):
        Path(ssh_key).expanduser().parent.mkdir(parents=True, exist_ok=True)
        run(["ssh-keygen", "-t", "ed25519", "-f", str(Path(ssh_key).expanduser())], check=False)
        p.say("  Register the matching .pub file in your RunPod account.")

    image = _ask_valid(p, "Docker image with a pinned tag (e.g. registry/xfti:1.0.0)", "",
                       lambda v: RunpodSection(max_price_per_hour=1, image=v))
    price = float(_ask_valid(p, "Maximum price per hour (USD)", "1.50", lambda v: RunpodSection(
        max_price_per_hour=float(v), image=image)))
    hours = float(_ask_valid(p, "Maximum runtime in hours", "4", lambda v: RunpodSection(
        max_price_per_hour=price, image=image, max_runtime_hours=float(v))))
    api_env = _ask_valid(p, "Environment variable that holds the RunPod API key (its NAME)", "RUNPOD_API_KEY",
                         lambda v: RunpodSection(max_price_per_hour=price, image=image, api_key_env=v))
    hf_env = p.ask("Environment variable that holds the read-only HF token (its NAME)", "HF_TOKEN")

    config = RemoteRunConfig.model_validate({
        "run": {"name": name, "mode": mode},
        "dataset": DatasetSection(path=dataset).model_dump(),
        "output": {"dir": output},
        "crypto": {"age_identity": identity, "age_recipient": recipient},
        "runpod": {"max_price_per_hour": price, "max_runtime_hours": hours, "image": image,
                   "api_key_env": api_env},
        "ssh": {"private_key": ssh_key},
        "huggingface": {"token_env": hf_env},
        # The remote GPU has 32 GB: the 12 GB flags would only make it slower.
        "training": {"total_steps": SMOKE_STEPS if mode == "smoke" else FULL_STEPS,
                     "low_vram_12gb": False, "activation_offload": False},
    })
    out_path.write_text(render_config(config), encoding="utf-8")
    if os.name == "posix":
        out_path.chmod(0o600)
    p.say(f"\nWrote {out_path}")
    return config

"""Secrets the user keeps on their own machine so they need not be typed on every run.

They live in `~/.xfti/secrets.toml`, one `NAME = "value"` per line, in a private folder and a file
only the user can read (mode 600). It is read when a secret is needed and never anywhere else:
not in `remote.toml` (that names the variable, and the validator rejects a pasted value), not in
the repository, not in the audit log, and not in any message this module raises.

Resolution order for each name, stopping at the first that has it:
  1. the environment variable of that name (so one run can override the stored value);
  2. the secrets file;
  3. asking the user, hidden, and offering to store the answer.

A file that other users could read is refused rather than trusted or silently fixed: the user
should know their secrets were exposed, and decide.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

SECRETS_FILE = Path("~/.xfti/secrets.toml").expanduser()
_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")


class SecretsError(Exception):
    """Never carries a secret's value; at most its name or the file's path."""


def _check_name(name: str) -> None:
    if not _NAME.match(name):
        raise SecretsError("a secret is named like an environment variable, e.g. HF_TOKEN")


def _clean(value: str) -> str:
    value = value.strip()
    if not value or any(ch.isspace() for ch in value):
        raise SecretsError("a token has no spaces or line breaks; it was probably pasted with extra text")
    return value


def _check_mode(path: Path) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise SecretsError(f"{path} can be read by other users (mode {mode:o}); run: chmod 600 {path}")


def load_secrets(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    _check_mode(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SecretsError(f"{path} could not be read as TOML") from None  # no content in the message
    return {k: v.strip() for k, v in data.items() if isinstance(v, str) and v.strip() and _NAME.match(k)}


def _write(path: Path, values: Mapping[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    body = "".join(f"{k} = {json.dumps(v)}\n" for k, v in sorted(values.items()))
    tmp = path.with_name(path.name + ".tmp")
    # Created private from the first byte: a chmod afterwards would leave a window.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(body)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def save_secret(path: Path, name: str, value: str) -> None:
    _check_name(name)
    stored = load_secrets(path)  # refuses a file with loose permissions before adding to it
    stored[name] = _clean(value)
    _write(path, stored)


def forget_secret(path: Path, name: str) -> bool:
    _check_name(name)
    stored = load_secrets(path)
    if name not in stored:
        return False
    del stored[name]
    _write(path, stored)
    return True


def stored_names(path: Path) -> list[str]:
    return sorted(load_secrets(path))


@dataclass
class Resolved:
    values: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)  # name -> where it came from; never the value


def resolve_secrets(
    names: list[str],
    env: Mapping[str, str],
    path: Path,
    *,
    ask: Callable[[str], str] | None = None,
    offer_save: Callable[[str], bool] | None = None,
) -> Resolved:
    result = Resolved()
    stored: dict[str, str] | None = None  # read lazily: an unreadable file matters only if it is needed
    for name in dict.fromkeys(names):
        _check_name(name)
        if (env.get(name) or "").strip():
            result.values[name], result.sources[name] = env[name].strip(), "the environment"
            continue
        if stored is None:
            stored = load_secrets(path)
        if name in stored:
            result.values[name], result.sources[name] = stored[name], str(path)
        elif ask is not None:
            typed = ask(name).strip()
            if not typed:
                continue
            result.values[name], result.sources[name] = _clean(typed), "what you typed"
            if offer_save is not None and offer_save(name):
                save_secret(path, name, typed)
                result.sources[name] = f"what you typed (now saved in {path})"
    return result

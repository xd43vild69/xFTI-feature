"""Filesystem discipline for checkpoints: atomic writes and retention.

A training run is killed by SIGTERM, an OOM, or a closed laptop far more often than it
finishes cleanly, so every write here assumes it may be interrupted halfway.

Free of torch — these operate on paths and a caller-supplied writer, not on tensors.
"""
from __future__ import annotations

import os
import re
from typing import Callable, Iterable, TypeVar

Logger = Callable[[str], None]

_V = TypeVar("_V")
_COMPILED = "_orig_mod"


def compiled_prefixes(model_names: Iterable[str]) -> set[str]:
    """Module paths that `torch.compile` wrapped, read off a model's parameter names.

    Compiling a block turns `blocks.0.attn.w` into `blocks.0._orig_mod.attn.w`; the prefix
    returned for it is `blocks.0`.
    """
    marker = f".{_COMPILED}."
    return {name.split(marker, 1)[0] for name in model_names if marker in name}


def align_to_compiled(state: dict[str, _V], model_names: Iterable[str]) -> dict[str, _V]:
    """Rename a checkpoint's keys to the names a compiled model actually has.

    Checkpoints are written without the compile wrapper (see `lora_io.export_lora` and
    PEFT's own save), but the trainer restores *after* compiling its blocks, so the
    model's names carry `_orig_mod` and PEFT's non-strict loader matches none of them.
    Keys already carrying the wrapper, or outside any compiled module, pass unchanged.
    """
    prefixes = compiled_prefixes(model_names)
    if not prefixes:
        return dict(state)
    marker = f".{_COMPILED}."
    renamed: dict[str, _V] = {}
    for key, value in state.items():
        if marker not in key:
            for prefix in prefixes:
                if key.startswith(prefix + "."):
                    key = f"{prefix}.{_COMPILED}.{key[len(prefix) + 1:]}"
                    break
        renamed[key] = value
    return renamed


def atomic_write(path: str, writer: Callable[[str], None]) -> None:
    """Write through a temp file then `os.replace` — atomic on POSIX and Windows.

    `writer` is called with the temp path. A crash mid-write leaves the previous file
    intact rather than a truncated one, which matters because a half-written adapter
    still loads and trains to garbage.
    """
    tmp = f"{path}.tmp"
    try:
        writer(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def rotate(output_dir: str, keep: int, prefix: str, log: Logger = print) -> list[str]:
    """Keep only the `keep` most recent per-step checkpoints; `keep <= 0` keeps all.

    Ordering comes from the step number parsed out of the filename, not ctime — ctime
    lies after a copy or an rsync, the step number does not. Never touches the FINAL
    export or any unrelated file. Returns the paths actually removed.

    `prefix` must match what the caller writes checkpoints as (state.py's
    `_checkpoint_prefix`) — this only *finds* checkpoints, it never writes them.
    """
    if keep <= 0:
        return []

    pattern = re.compile(re.escape(prefix) + r"_step_(\d+)\.safetensors")
    found: list[tuple[int, str]] = []
    for name in os.listdir(output_dir):
        match = pattern.fullmatch(name)
        if match:
            found.append((int(match.group(1)), os.path.join(output_dir, name)))
    found.sort(key=lambda pair: pair[0])

    removed: list[str] = []
    for _, path in found[:-keep]:
        try:
            os.remove(path)
            removed.append(path)
            log(f"  ↳ pruned old checkpoint / checkpoint antiguo eliminado: "
                f"{os.path.basename(path)}")
        except OSError as exc:
            log(f"  [!] Could not prune {os.path.basename(path)}: {exc}")
    return removed


def belongs_to_run(run_id_file: str, run_id: str) -> bool:
    """True when the checkpoint in this output dir belongs to the current pipeline run.

    Without a run id (standalone trainer) any checkpoint is accepted. With one, a
    checkpoint from an earlier run must be discarded: otherwise the phase would restore
    it with start_step == total_steps, ignore `init_lora_from`, and run an empty loop.
    """
    if not run_id:
        return True
    try:
        with open(run_id_file, "r", encoding="utf-8") as handle:
            return handle.read().strip() == run_id
    except Exception:
        return False

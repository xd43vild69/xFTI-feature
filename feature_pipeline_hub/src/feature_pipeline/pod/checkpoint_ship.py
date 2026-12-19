"""Runs inside the pod during training: seal each finished LoRA as it appears.

The final seal still happens, and is still the authoritative result. This only makes the
checkpoints the trainer writes along the way reachable before the end, so a pod that dies,
or a download that fails, no longer takes hours of training with it.

Each checkpoint is sealed to the user's PUBLIC key like the final result, under a name that
carries no trainer filename (`ckpt-0001.age`). A file counts as finished only when its
safetensors header agrees with its size AND it did not change between two looks; the trainer
writes the export in place, so a file caught half-written must be skipped, not sealed.
Nothing here may disturb training: every failure becomes an event and the loop goes on.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from feature_pipeline.infrastructure.remote_output import RESULT_SUFFIXES, seal_weights, weights_complete
from feature_pipeline.infrastructure.remote_package import Encryptor, age_encrypt

SEALED_PREFIX = "ckpt-"
Emit = Callable[..., Any]


class CheckpointShipper:
    def __init__(self, out_dir: Path, sealed_dir: Path, recipient: str, emit: Emit, *,
                 encryptor: Encryptor = age_encrypt, poll_seconds: float = 30.0) -> None:
        self._out, self._sealed, self._recipient = out_dir, sealed_dir, recipient
        self._emit, self._encryptor, self._poll = emit, encryptor, poll_seconds
        self._done: set[str] = set()
        self._seen: dict[str, tuple[int, int]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        sealed_dir.mkdir(parents=True, exist_ok=True)
        for stale in sealed_dir.glob(f"{SEALED_PREFIX}*.age"):  # a reused pod may hold an earlier run's
            stale.unlink(missing_ok=True)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="checkpoint-shipper", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Called once the trainer has exited: nothing is being written, so no stability wait."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.scan(final=True)

    def _loop(self) -> None:
        while not self._stop.wait(self._poll):
            self.scan()

    def scan(self, *, final: bool = False) -> None:
        try:
            candidates = sorted(
                (p for p in self._out.iterdir()
                 if p.is_file() and not p.is_symlink() and p.suffix.lower() in RESULT_SUFFIXES
                 and p.name not in self._done),
                key=lambda p: p.stat().st_mtime,
            )
        except OSError:
            return
        for path in candidates:
            try:
                stat = path.stat()
                signature = (stat.st_size, stat.st_mtime_ns)
                if not weights_complete(path):
                    continue
                if not final and self._seen.get(path.name) != signature:
                    self._seen[path.name] = signature  # first look: confirm it is still on the next
                    continue
                self._ship(path)
            except Exception as e:  # noqa: BLE001 - sealing must never reach the training run
                self._done.add(path.name)
                self._emit("checkpoint_seal_failed", reason=type(e).__name__)

    def _ship(self, path: Path) -> None:
        self._done.add(path.name)
        index = len(self._done)
        dest = self._sealed / f"{SEALED_PREFIX}{index:04d}.age"
        report = seal_weights(self._out, path, self._recipient, dest, encryptor=self._encryptor)
        self._emit("checkpoint_sealed", index=index, report=json.loads(report.to_json()))

"""Fetch each LoRA the pod seals while it trains, without ever touching the final result.

The pod reports `checkpoint_sealed` events on the stream the entrypoint already uses. A
background thread downloads each one over its own SSH connection and verifies it with
`receive_output`, the same gate the final result passes: a checkpoint that does not match what
the pod described is dropped and reported, never kept half-trusted.

These are a safety net and a preview, not the result. They land beside the final folder
(`<run>.checkpoints/0001/...`), because `receive_output` refuses to mix files into a used folder
and the final download must still find its own empty. Nothing here may fail the run: every
problem becomes a note.
"""

from __future__ import annotations

import json
import queue
import re
import threading
from collections.abc import Callable
from pathlib import Path

from feature_pipeline.infrastructure.remote_output import ReceivedOutput, SealedOutput, receive_output
from feature_pipeline.infrastructure.remote_package import Decryptor, PackageError
from feature_pipeline.orchestrator import job as jobmod
from feature_pipeline.orchestrator.interfaces import RemoteSession

# The pod is not trusted to name a path: only this exact shape is ever requested.
_SEALED_NAME = re.compile(r"ckpt-\d{4}\.age")


class CheckpointFetcher:
    def __init__(self, session: RemoteSession, identity: Path, dest_root: Path, workdir: Path,
                 decryptor: Decryptor, *, attempts: int = 3, sleep: Callable[[float], None] = lambda _s: None,
                 retry_seconds: float = 5.0,
                 on_event: Callable[[dict[str, object]], None] = lambda _e: None) -> None:
        self._session, self._identity, self._root, self._workdir = session, identity, dest_root, workdir
        self._decryptor, self._attempts, self._sleep, self._retry = decryptor, attempts, sleep, retry_seconds
        self._on_event = on_event
        self._queue: queue.Queue[dict[str, object] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="checkpoint-fetcher", daemon=True)
        self.received: dict[int, ReceivedOutput] = {}
        self.problems: list[str] = []
        self._thread.start()

    def submit(self, event: dict[str, object]) -> None:
        if event.get("event") == "checkpoint_sealed":
            self._queue.put(event)

    def close(self) -> None:
        """Wait for what was already announced; the caller is about to download the final result."""
        self._queue.put(None)
        self._thread.join()

    def _loop(self) -> None:
        while (event := self._queue.get()) is not None:
            try:
                self._fetch(event)
            except Exception as e:  # noqa: BLE001 - a checkpoint must never fail the run
                self.problems.append(f"checkpoint fetch crashed: {type(e).__name__}")

    def _fetch(self, event: dict[str, object]) -> None:
        index = event.get("index")
        report_raw = event.get("report")
        if not isinstance(index, int) or not isinstance(report_raw, dict):
            self.problems.append("a checkpoint announcement was malformed and was ignored")
            return
        try:
            report = SealedOutput.from_json(json.dumps(report_raw))
        except PackageError as e:
            self.problems.append(f"checkpoint {index}: {e}")
            return
        if not _SEALED_NAME.fullmatch(report.file):
            self.problems.append(f"checkpoint {index}: the pod named an unexpected file and it was not requested")
            return
        local = self._workdir / report.file
        last = ""
        for i in range(self._attempts):
            try:
                self._session.download(f"{jobmod.REMOTE_SEALED_DIR}/{report.file}", local)
                got = receive_output(local, report, self._identity, self._root / f"{index:04d}",
                                     decryptor=self._decryptor)
                self.received[index] = got
                self._on_event({"event": "checkpoint_received", "index": index})
                return
            except (PackageError, OSError) as e:
                last = f"{type(e).__name__}: {e}"
                if i < self._attempts - 1:
                    self._sleep(self._retry)
            finally:
                local.unlink(missing_ok=True)
        self.problems.append(f"checkpoint {index} could not be downloaded and verified ({last}); "
                             "the final result still includes it")

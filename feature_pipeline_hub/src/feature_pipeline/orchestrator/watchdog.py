"""A local timer that destroys the pod at the deadline, whatever else happens.

This is the layer that does not depend on the pod: if the entrypoint hangs, the SSH session
dies or the orchestrator's own logic is stuck, the deadline still ends the billing. It runs as
a daemon thread inside `run`; a separate detached process (for the case where the whole
orchestrator is killed) would use the same `enforce` function.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from feature_pipeline.orchestrator.destroy import destroy_and_confirm
from feature_pipeline.orchestrator.interfaces import RunpodClient


def enforce(
    client: RunpodClient,
    pod_id: str,
    deadline: float | Callable[[], float],
    *,
    stop: threading.Event | None = None,
    clock: Callable[[], float] = time.monotonic,
    poll_seconds: float = 5.0,
) -> bool:
    """Wait until `deadline` (on `clock`) unless `stop` is set; then destroy. True if it destroyed.

    `deadline` may be a function, so it can be moved while this waits (see `Watchdog.rearm`).
    """
    stop = stop or threading.Event()
    current = deadline if callable(deadline) else (lambda: deadline)
    while clock() < current():
        if stop.wait(min(poll_seconds, max(current() - clock(), 0.0))):
            return False
    if stop.is_set():
        return False
    destroy_and_confirm(client, pod_id)
    return True


class Watchdog:
    def __init__(self, client: RunpodClient, pod_id: str, seconds: float, *, poll_seconds: float = 5.0) -> None:
        self._stop = threading.Event()
        self.fired = False
        self._deadline = time.monotonic() + seconds

        def target() -> None:
            self.fired = enforce(client, pod_id, lambda: self._deadline, stop=self._stop, poll_seconds=poll_seconds)

        self._thread = threading.Thread(target=target, name=f"watchdog-{pod_id}", daemon=True)

    def start(self) -> Watchdog:
        self._thread.start()
        return self

    def rearm(self, seconds: float) -> None:
        """Move the deadline to `seconds` from now: the time the run really has changes as it advances."""
        self._deadline = time.monotonic() + seconds

    def cancel(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

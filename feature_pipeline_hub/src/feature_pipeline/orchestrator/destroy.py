"""Destroy a pod and prove it is gone. Shared by `run`, `sweep` and the watchdog."""

from __future__ import annotations

import time
from collections.abc import Callable

from feature_pipeline.orchestrator.interfaces import RunpodClient


def destroy_and_confirm(
    client: RunpodClient,
    pod_id: str,
    *,
    attempts: int = 5,
    wait_seconds: float = 3.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Terminate, then check by API that the pod no longer exists. False if it still does.

    A failed terminate call is retried, not trusted: the only acceptable end state is the
    provider saying the pod is gone.
    """
    for i in range(attempts):
        try:
            if client.get_pod(pod_id) is None:
                return True
            client.terminate_pod(pod_id)
            if client.get_pod(pod_id) is None:
                return True
        except Exception:  # noqa: BLE001 - any provider/network error means "try again"
            pass
        if i < attempts - 1:
            sleep(wait_seconds)
    return False

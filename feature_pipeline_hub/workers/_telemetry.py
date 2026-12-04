"""JSON Lines lifecycle events for the vendored, detached workers.

precache_worker.py and train_worker.py are ported byte-for-byte from LoRAlab
(see their own docstrings) so they stay easy to diff against the upstream
project as it evolves — nothing in their bodies should be touched to add
logging. This module is imported only from their `if __name__ == "__main__":`
blocks, wrapping the vendored entrypoint call rather than instrumenting it:
the free-text log output stays byte-identical, and one structured event per
lifecycle transition rides alongside it on the same stdout stream.

Mirrors the WorkerLifecycleEvent schema in
src/feature_pipeline/domain/worker_contracts.py — kept as plain dicts here
because these workers run in training_runtime/venv, a separate interpreter
from the hub's own (pydantic-free by design, same reason recaption_worker.py
builds its events as dicts instead of importing the hub's models).
"""

import json
import os
import time
import urllib.request


def emit_lifecycle(event: str, worker: str, **fields) -> None:
    print(
        json.dumps(
            {
                "event": event,
                "worker": worker,
                "run_id": os.environ.get("FTI_RUN_ID", ""),
                "timestamp": time.time(),
                **fields,
            }
        ),
        flush=True,
    )
    notify_finished(event, worker, **fields)


# Opt-in push when a *training* run ends, for the case the hub's page is closed: the worker
# is detached and outlives the browser, so it is the only process that is certainly alive at
# the moment of finishing. Off unless FTI_NOTIFY_URL is set; the body is ntfy-compatible
# (plain text, `Title` header), which also suits most generic webhooks. Nothing about the
# dataset is sent — only the outcome, the duration and the run id.
def notify_finished(event: str, worker: str, **fields) -> None:
    url = os.environ.get("FTI_NOTIFY_URL", "").strip()
    if not url or not worker.startswith("train") or event not in ("worker_finished", "worker_failed"):
        return
    if event == "worker_finished":
        minutes = float(fields.get("duration_seconds") or 0.0) / 60.0
        title, body = "Entrenamiento terminado", f"Duró {minutes:.0f} min. Registra tu veredicto en el hub."
    else:
        title, body = "Entrenamiento falló", str(fields.get("error") or "Sin detalle")[:300]
    run_id = os.environ.get("FTI_RUN_ID", "")
    if run_id:
        body += f" (run {run_id[:8]})"
    request = urllib.request.Request(
        url, data=body.encode("utf-8"), headers={"Title": title}, method="POST"
    )
    try:
        urllib.request.urlopen(request, timeout=5).close()  # noqa: S310 - URL is operator-configured
    except Exception:
        # A notification must never turn a finished run into a failed one.
        pass

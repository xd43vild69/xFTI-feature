"""Find pods this tool created and left behind, and optionally destroy them."""

from __future__ import annotations

from dataclasses import dataclass

from feature_pipeline.orchestrator.destroy import destroy_and_confirm
from feature_pipeline.orchestrator.interfaces import NAME_PREFIX, Pod, RunpodClient


@dataclass(frozen=True)
class SweepResult:
    found: list[Pod]
    destroyed: list[str]
    still_alive: list[str]


def find_strays(client: RunpodClient, *, exclude: set[str] | None = None) -> list[Pod]:
    skip = exclude or set()
    return [p for p in client.list_pods()
            if p.name.startswith(NAME_PREFIX) and p.status != "terminated" and p.id not in skip]


def sweep(client: RunpodClient, *, destroy: bool, exclude: set[str] | None = None, **kw: object) -> SweepResult:
    """Only pods named `xfti-*` are ever touched; anything else in the account is left alone."""
    found = find_strays(client, exclude=exclude)
    destroyed: list[str] = []
    alive: list[str] = []
    if destroy:
        for pod in found:
            ok = destroy_and_confirm(client, pod.id, **kw)  # type: ignore[arg-type]
            (destroyed if ok else alive).append(pod.id)
    else:
        alive = [p.id for p in found]
    return SweepResult(found, destroyed, alive)

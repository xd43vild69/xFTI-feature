"""The two services the orchestrator talks to, as interfaces: the pod provider and SSH.

Everything in this package is written against these, never against RunPod or OpenSSH, so the
whole run (retries, failure paths, destruction, audit) is tested with fakes and the real
adapters (`adapters.py`) only have to satisfy the same few methods. Nothing here carries a
secret: an envelope goes through `RemoteSession.run(stdin_text=...)`, never through a spec,
a command line or an environment variable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

NAME_PREFIX = "xfti-"  # every pod this tool creates is named with it, so `sweep` can find strays


@dataclass(frozen=True)
class PodSpec:
    name: str
    image: str
    gpu: str
    container_disk_gb: int
    max_price_per_hour: float
    cloud: str = "secure"
    ports: tuple[str, ...] = ("22/tcp",)  # SSH only; no HTTP service is ever exposed
    interruptible: bool = False  # never spot: a 2 h run would lose its progress


@dataclass(frozen=True)
class Pod:
    id: str
    name: str
    status: str  # "creating" | "running" | "terminated" | other provider values
    host: str = ""
    ssh_port: int = 22
    gpu: str = ""
    cost_per_hour: float = 0.0


class RunpodClient(Protocol):
    def create_pod(self, spec: PodSpec) -> Pod: ...
    def get_pod(self, pod_id: str) -> Pod | None:
        """The pod, or None once it no longer exists."""
        ...
    def list_pods(self) -> list[Pod]: ...
    def terminate_pod(self, pod_id: str) -> None:
        """Destroy it (terminate, not stop: stopping keeps the disk)."""
        ...


class RemoteSession(Protocol):
    def host_fingerprint(self) -> str: ...
    def upload(self, local: Path, remote: str) -> None: ...
    def download(self, remote: str, local: Path) -> None: ...
    def run(self, command: str, *, stdin_text: str | None = None,
            on_line: Callable[[str], None] | None = None) -> int:
        """Run a command; stream stdout lines to `on_line`; return the exit code."""
        ...
    def close(self) -> None: ...


class SessionFactory(Protocol):
    def open(self, pod: Pod) -> RemoteSession: ...


@dataclass
class Events:
    """What the pod reported while it ran. Phase names and numbers only."""

    lines: list[dict[str, object]] = field(default_factory=list)

    def find(self, name: str) -> dict[str, object] | None:
        for e in reversed(self.lines):
            if e.get("event") == name:
                return e
        return None

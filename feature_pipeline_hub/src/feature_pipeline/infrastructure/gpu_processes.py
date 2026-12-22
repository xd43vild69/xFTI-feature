"""Who is holding the GPU, and a guarded way to ask one of them to let go.

A training that fits a 12 GB card by a few hundred MiB fails when something else (a ComfyUI
left open, a browser tab) holds half a GiB. The hub's own jobs are already tracked in
SQLite; this reads what is *not* the hub's, through `nvidia-smi`, and can end one process on
the operator's say-so.

Two rules shape it. Nothing here ever decides to end a process: `terminate` runs only for a
pid the operator picked, and it re-checks, at the moment of the signal, that the pid is still
on the GPU and still safe to signal (a pid can be reused between listing and clicking).
And `nvidia-smi`'s compute list shows only compute clients, so the free-memory figure is
read separately and is the one to judge by: a desktop or browser holding graphics memory
counts there without appearing in the list.
"""

from __future__ import annotations

import csv
import io
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from feature_pipeline.infrastructure import training_runner

MIB_PER_GIB = 1024

# A process whose name matches one of these is the desktop itself: ending it closes the
# operator's session, not a program they can reopen. Never offered for termination.
_SESSION_PROCESS_NAMES = frozenset({
    "xorg", "xwayland", "gnome-shell", "gnome-session", "kwin_x11", "kwin_wayland",
    "plasmashell", "sddm", "gdm", "gdm3", "lightdm", "mutter", "sway", "hyprland",
    "systemd", "init",
})

Runner = Callable[[list[str]], str]


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    name: str  # executable name, as nvidia-smi reports it
    command: str  # command line from /proc, so two "python" processes can be told apart
    used_mib: int
    # Why the panel must not offer to end it; None means the operator may.
    protected_reason: str | None = None

    @property
    def can_terminate(self) -> bool:
        return self.protected_reason is None


@dataclass(frozen=True)
class GpuStatus:
    available: bool
    total_mib: int = 0
    free_mib: int = 0
    processes: tuple[GpuProcess, ...] = ()
    error: str | None = None


class TerminateOutcome:
    """Plain string constants: the UI only branches on them."""

    ENDED = "ended"
    STILL_RUNNING = "still_running"  # ignored SIGTERM within the wait; offer force
    NOT_ON_GPU = "not_on_gpu"  # the pid is no longer a GPU process (gone, or reused)
    REFUSED = "refused"


@dataclass(frozen=True)
class TerminateResult:
    outcome: str
    detail: str = ""


def _run_nvidia_smi(args: list[str]) -> str:
    completed = subprocess.run(
        ["nvidia-smi", *args], capture_output=True, text=True, timeout=10, check=True
    )
    return completed.stdout


def parse_compute_apps(text: str) -> list[tuple[int, str, int]]:
    """`pid, process_name, used_gpu_memory` rows → (pid, executable name, MiB).

    Rows that do not parse are skipped: `[N/A]` memory is reported for processes in other
    containers, and one odd row must not hide the rest.
    """
    rows: list[tuple[int, str, int]] = []
    for record in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(record) < 3:
            continue
        try:
            pid = int(record[0].strip())
        except ValueError:
            continue
        path = record[1].strip()
        try:
            used = int(record[2].strip())
        except ValueError:
            used = 0
        rows.append((pid, os.path.basename(path) or path, used))
    return rows


def parse_memory(text: str) -> tuple[int, int] | None:
    """`memory.total, memory.free` (MiB, first GPU) → (total, free), or None if unreadable."""
    for record in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(record) < 2:
            continue
        try:
            return int(record[0].strip()), int(record[1].strip())
        except ValueError:
            continue
    return None


def _command_line(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()


def _owned_by_current_user(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}").stat().st_uid == os.getuid()
    except OSError:
        return False


def protection_for(
    pid: int,
    name: str,
    *,
    hub_pids: Iterable[int] = (),
    own_pids: Iterable[int] | None = None,
    owned_by_user: Callable[[int], bool] = _owned_by_current_user,
) -> str | None:
    """Why `pid` must not be offered for termination, or None when it may be."""
    mine = set(own_pids) if own_pids is not None else {os.getpid(), os.getppid()}
    if pid in mine:
        return "Es este mismo programa."
    if pid <= 1:
        return "Proceso del sistema."
    if pid in set(hub_pids):
        return "Es un trabajo del hub: se detiene desde «Stop & Release GPU», que guarda un checkpoint."
    if name.lower() in _SESSION_PROCESS_NAMES:
        return "Es parte de tu sesión de escritorio."
    if not owned_by_user(pid):
        return "Pertenece a otro usuario."
    return None


def read_gpu_status(
    *,
    hub_pids: Iterable[int] = (),
    runner: Runner = _run_nvidia_smi,
) -> GpuStatus:
    """The GPU's free memory and the compute processes on it, with each one's protection."""
    hub = set(hub_pids)
    try:
        memory_text = runner([
            "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits",
        ])
        apps_text = runner([
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
    except FileNotFoundError:
        return GpuStatus(available=False, error="nvidia-smi no está instalado o no está en el PATH.")
    except (subprocess.SubprocessError, OSError) as exc:
        return GpuStatus(available=False, error=f"nvidia-smi falló: {exc}")

    memory = parse_memory(memory_text)
    if memory is None:
        return GpuStatus(available=False, error="No se pudo leer la memoria de la GPU.")

    processes = tuple(
        GpuProcess(
            pid=pid,
            name=name,
            command=_command_line(pid),
            used_mib=used,
            protected_reason=protection_for(pid, name, hub_pids=hub),
        )
        for pid, name, used in parse_compute_apps(apps_text)
    )
    return GpuStatus(
        available=True, total_mib=memory[0], free_mib=memory[1], processes=processes
    )


def terminate(
    pid: int,
    *,
    hub_pids: Iterable[int] = (),
    force: bool = False,
    wait_seconds: float = 5.0,
    status_reader: Callable[..., GpuStatus] = read_gpu_status,
    is_alive: Callable[[int], bool] = training_runner.is_process_alive,
    sleep: Callable[[float], None] = time.sleep,
) -> TerminateResult:
    """Ask the operator-chosen `pid` to stop: SIGTERM, or SIGKILL when `force`.

    Re-reads the GPU first. The pid the operator saw may have exited and been reused by an
    unrelated program in the meantime, and the signal would go to whatever holds it now.
    """
    status = status_reader(hub_pids=hub_pids)
    current = next((p for p in status.processes if p.pid == pid), None)
    if current is None:
        return TerminateResult(
            TerminateOutcome.NOT_ON_GPU, "Ese proceso ya no está usando la GPU."
        )
    if not current.can_terminate:
        return TerminateResult(TerminateOutcome.REFUSED, current.protected_reason or "")

    try:
        os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        return TerminateResult(TerminateOutcome.ENDED, "El proceso ya había terminado.")
    except PermissionError:
        return TerminateResult(TerminateOutcome.REFUSED, "Sin permiso para señalar ese proceso.")

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if not is_alive(pid):
            return TerminateResult(TerminateOutcome.ENDED)
        sleep(0.2)
    if not is_alive(pid):
        return TerminateResult(TerminateOutcome.ENDED)
    return TerminateResult(
        TerminateOutcome.STILL_RUNNING,
        "No terminó con SIGTERM; puedes forzarlo (SIGKILL), pero perderá lo que no haya guardado.",
    )


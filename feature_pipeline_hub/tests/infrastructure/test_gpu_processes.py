import os
import signal
import subprocess
import sys

import pytest

from feature_pipeline.infrastructure import gpu_processes
from feature_pipeline.infrastructure.gpu_processes import (
    GpuProcess,
    GpuStatus,
    TerminateOutcome,
)

APPS = "2110, /home/d13/lab/ComfyUI/venv/bin/python, 6328\n4242, /usr/bin/Xorg, 150\n"
MEMORY = "12282, 5663\n"


def _runner(apps: str = APPS, memory: str = MEMORY):
    def run(args: list[str]) -> str:
        return memory if args[0].startswith("--query-gpu") else apps

    return run


def test_parses_compute_apps_to_pid_executable_and_mib():
    assert gpu_processes.parse_compute_apps(APPS) == [
        (2110, "python", 6328),
        (4242, "Xorg", 150),
    ]


def test_a_row_with_unavailable_memory_is_kept_and_a_garbled_one_skipped():
    text = "10, /usr/bin/foo, [N/A]\nnot-a-pid, bar, 5\n11, /usr/bin/baz, 7\n"

    assert gpu_processes.parse_compute_apps(text) == [(10, "foo", 0), (11, "baz", 7)]


def test_parses_total_and_free_memory():
    assert gpu_processes.parse_memory(MEMORY) == (12282, 5663)
    assert gpu_processes.parse_memory("garbage") is None


def test_status_lists_processes_with_free_memory(monkeypatch):
    monkeypatch.setattr(gpu_processes, "_command_line", lambda pid: f"cmd-{pid}")
    monkeypatch.setattr(gpu_processes, "_owned_by_current_user", lambda pid: True)

    status = gpu_processes.read_gpu_status(runner=_runner())

    assert status.available
    assert (status.total_mib, status.free_mib) == (12282, 5663)
    assert [(p.pid, p.name, p.used_mib, p.command) for p in status.processes] == [
        (2110, "python", 6328, "cmd-2110"),
        (4242, "Xorg", 150, "cmd-4242"),
    ]


def test_missing_nvidia_smi_is_reported_not_raised():
    def missing(args: list[str]) -> str:
        raise FileNotFoundError

    status = gpu_processes.read_gpu_status(runner=missing)

    assert not status.available
    assert "nvidia-smi" in (status.error or "")


@pytest.mark.parametrize(
    ("pid", "name", "hub", "owned", "expected"),
    [
        (100, "python", (), True, None),
        (os.getpid(), "python", (), True, "Es este mismo programa."),
        (1, "init", (), True, "Proceso del sistema."),
        (100, "python", (100,), True, "hub"),
        (100, "Xorg", (), True, "sesión de escritorio"),
        (100, "gnome-shell", (), True, "sesión de escritorio"),
        (100, "python", (), False, "otro usuario"),
    ],
)
def test_protection_rules(pid, name, hub, owned, expected):
    reason = gpu_processes.protection_for(
        pid, name, hub_pids=hub, owned_by_user=lambda _pid: owned
    )

    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


def _status_with(*processes: GpuProcess) -> GpuStatus:
    return GpuStatus(available=True, total_mib=12000, free_mib=1000, processes=processes)


@pytest.fixture
def sleeper():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield proc
    proc.kill()
    proc.wait()


def _terminate(pid, status, **kwargs):
    return gpu_processes.terminate(pid, status_reader=lambda **_: status, **kwargs)


def test_terminate_ends_a_listed_process(sleeper):
    status = _status_with(GpuProcess(sleeper.pid, "python", "", 100))

    result = _terminate(sleeper.pid, status, is_alive=lambda pid: sleeper.poll() is None)

    assert result.outcome == TerminateOutcome.ENDED
    assert sleeper.wait(timeout=5) == -signal.SIGTERM


def test_terminate_refuses_a_pid_that_is_not_on_the_gpu(sleeper):
    # The pid could have been reused by an unrelated program since the list was read.
    result = _terminate(sleeper.pid, _status_with())

    assert result.outcome == TerminateOutcome.NOT_ON_GPU
    assert sleeper.poll() is None


def test_terminate_refuses_a_protected_process(sleeper):
    status = _status_with(GpuProcess(sleeper.pid, "python", "", 100, protected_reason="no"))

    result = _terminate(sleeper.pid, status)

    assert result.outcome == TerminateOutcome.REFUSED
    assert sleeper.poll() is None


def test_a_process_that_ignores_sigterm_is_reported_and_force_kills_it():
    proc = subprocess.Popen([
        sys.executable, "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(60)",
    ], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
        status = _status_with(GpuProcess(proc.pid, "python", "", 100))
        alive = lambda pid: proc.poll() is None  # noqa: E731

        soft = _terminate(proc.pid, status, is_alive=alive, wait_seconds=0.5)
        assert soft.outcome == TerminateOutcome.STILL_RUNNING

        hard = _terminate(proc.pid, status, is_alive=alive, force=True)
        assert hard.outcome == TerminateOutcome.ENDED
        assert proc.wait(timeout=5) == -signal.SIGKILL
    finally:
        proc.kill()
        proc.wait()

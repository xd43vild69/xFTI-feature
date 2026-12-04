from __future__ import annotations

import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers"))
import _telemetry  # noqa: E402


class _Sink(BaseHTTPRequestHandler):
    received: list[tuple[str, str]] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        _Sink.received.append((self.headers.get("Title", ""), self.rfile.read(length).decode()))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def sink():
    _Sink.received = []
    server = HTTPServer(("127.0.0.1", 0), _Sink)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/topic"
    server.shutdown()


def test_finished_training_run_is_pushed(sink, monkeypatch, capsys):
    monkeypatch.setenv("FTI_NOTIFY_URL", sink)
    monkeypatch.setenv("FTI_RUN_ID", "abcdef1234567890")
    _telemetry.emit_lifecycle("worker_finished", "train", duration_seconds=7200)
    title, body = _Sink.received[0]
    assert title == "Entrenamiento terminado"
    assert "120 min" in body and "abcdef12" in body
    # The lifecycle line the hub reads back is still the last thing on stdout.
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith('{"event": "worker_finished"')


def test_failure_carries_the_error(sink, monkeypatch):
    monkeypatch.setenv("FTI_NOTIFY_URL", sink)
    _telemetry.emit_lifecycle("worker_failed", "train", error="CUDA out of memory")
    assert _Sink.received[0] == ("Entrenamiento falló".encode().decode(), "CUDA out of memory")


@pytest.mark.parametrize(
    ("event", "worker"),
    [("worker_started", "train"), ("worker_finished", "precache")],
)
def test_other_events_and_workers_stay_quiet(sink, monkeypatch, event, worker):
    monkeypatch.setenv("FTI_NOTIFY_URL", sink)
    _telemetry.emit_lifecycle(event, worker)
    assert _Sink.received == []


def test_unset_url_does_nothing(monkeypatch):
    monkeypatch.delenv("FTI_NOTIFY_URL", raising=False)
    _telemetry.emit_lifecycle("worker_finished", "train", duration_seconds=1)


def test_unreachable_url_never_raises(monkeypatch):
    monkeypatch.setenv("FTI_NOTIFY_URL", "http://127.0.0.1:1/none")
    _telemetry.emit_lifecycle("worker_finished", "train", duration_seconds=1)

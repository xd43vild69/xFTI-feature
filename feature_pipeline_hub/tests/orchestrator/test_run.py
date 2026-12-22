import json
import os
from pathlib import Path

import pytest

from feature_pipeline.orchestrator.audit import read_records
from feature_pipeline.orchestrator.run import OrchestrationError, execute_run

from .helpers import HF_TOKEN, RUN_IDENTITY, Behavior, FakeRunpod, make_config, make_deps


def _run(tmp_path, behavior=None, client=None, config_kw=None, deps_kw=None, safety=None):
    cfg = make_config(tmp_path, **(config_kw or {}))
    if safety:
        cfg = cfg.model_copy(update={"safety": cfg.safety.model_copy(update=safety)})
    client = client or FakeRunpod()
    deps, sessions = make_deps(tmp_path, client, behavior, **(deps_kw or {}))
    return execute_run(cfg, deps), client, sessions, cfg


def test_happy_path_returns_a_verified_lora_and_leaves_no_pod(tmp_path):
    result, client, sessions, cfg = _run(tmp_path)
    assert result.ok and result.destruction_confirmed
    assert (result.received.directory / "lora_final.safetensors").read_bytes() == b"LORA-WEIGHTS" * 100
    assert client.pods == {} and client.terminated == ["pod1"]
    spec = client.specs[0]
    assert spec.name == "xfti-t-001-1" and spec.ports == ("22/tcp",) and not spec.interruptible and spec.cloud == "secure"


def test_secrets_travel_only_on_stdin_and_never_reach_commands_audit_or_spec(tmp_path):
    result, client, sessions, cfg = _run(tmp_path)
    session = sessions.sessions[0]
    for command in session.commands:
        assert HF_TOKEN not in command and "SECRET-KEY" not in command
    assert len(session.stdin_seen) == 1
    envelope = json.loads(session.stdin_seen[0])
    assert envelope["hf_token"] == HF_TOKEN and "AGE-SECRET-KEY-1RUNIDENTITYSECRET" in envelope["identity"]
    assert HF_TOKEN not in repr(client.specs) and RUN_IDENTITY not in repr(client.specs)
    audit_text = Path(cfg.safety.audit_log).read_text()
    for needle in (HF_TOKEN, "SECRET", "PIXELS", "CAPTION", "AGE-SECRET"):
        assert needle not in audit_text


def test_audit_record_has_what_happened_and_is_private(tmp_path):
    result, client, sessions, cfg = _run(tmp_path)
    (rec,) = read_records(Path(cfg.safety.audit_log))
    assert rec["outcome"] == "completed" and rec["pod_destroyed"] and rec["destruction_confirmed"]
    assert rec["pod_ids"] == ["pod1"] and "lora_final.safetensors" in rec["lora_files"]
    assert oct(Path(cfg.safety.audit_log).stat().st_mode & 0o777) == "0o600"


def test_a_slow_host_is_destroyed_and_the_next_pod_is_tried(tmp_path):
    result, client, _, _ = _run(tmp_path, Behavior(exit_codes={1: 4}))
    assert result.ok and result.pod_ids == ["pod1", "pod2"]
    assert client.terminated == ["pod1", "pod2"] and client.pods == {}


def test_every_attempt_rejected_ends_cleanly_without_a_result(tmp_path):
    result, client, _, cfg = _run(tmp_path, Behavior(exit_codes={1: 5, 2: 5}))
    assert result.outcome == "bad_environment" and result.received is None
    assert client.pods == {} and any("gave up" in n for n in result.notes)
    assert read_records(Path(cfg.safety.audit_log))[0]["attempts"] == 2


def test_a_pod_that_never_becomes_ready_is_destroyed_and_retried(tmp_path):
    client = FakeRunpod(never_ready=True)
    result, _, _, _ = _run(tmp_path, client=client)
    assert result.outcome == "pod_not_ready" and result.pod_ids == ["pod1", "pod2"] and client.pods == {}


def test_a_code_bundle_that_does_not_match_stops_before_any_secret_is_sent(tmp_path):
    result, client, sessions, _ = _run(tmp_path, Behavior(bundle_mismatch=True))
    assert result.outcome == "error" and client.pods == {}
    assert sessions.sessions[0].stdin_seen == []


def test_a_failed_bootstrap_destroys_the_pod_without_sending_secrets(tmp_path):
    result, client, sessions, _ = _run(tmp_path, Behavior(bootstrap_exit=1))
    assert result.outcome == "error" and client.pods == {} and sessions.sessions[0].stdin_seen == []


def test_a_connection_error_mid_run_still_destroys_the_pod(tmp_path):
    result, client, _, _ = _run(tmp_path, Behavior(upload_error=True))
    assert client.pods == {} and result.destruction_confirmed


def test_a_failed_training_returns_the_partial_result_but_is_not_ok(tmp_path):
    result, client, _, _ = _run(tmp_path, Behavior(train_exit=1))
    assert result.outcome == "failed" and not result.ok
    assert result.received is not None and client.pods == {}


def test_download_that_recovers_on_retry_succeeds(tmp_path):
    result, client, _, _ = _run(tmp_path, Behavior(download_fails_for=1))
    assert result.ok and client.pods == {}


def test_corrupt_download_is_never_accepted(tmp_path):
    result, client, _, cfg = _run(tmp_path, Behavior(corrupt_download=True), deps_kw={"confirm": lambda p: True})
    assert result.received is None and not result.ok
    assert not (Path(cfg.output.dir) / "t-001").exists()


def test_unrecoverable_download_keeps_the_pod_unless_the_user_agrees_to_lose_the_result(tmp_path):
    kept, client, _, _ = _run(tmp_path, Behavior(download_fails_for=99))
    assert kept.outcome == "pod_kept" and kept.kept_pod == "pod1" and "pod1" in client.pods
    assert not kept.destruction_confirmed and any("KEPT" in n for n in kept.notes)

    asked = []
    (tmp_path / "b").mkdir()
    gone, client2, _, _ = _run(tmp_path / "b", Behavior(download_fails_for=99),
                               deps_kw={"confirm": lambda p: asked.append(p) or True})
    assert gone.outcome == "failed" and client2.pods == {} and len(asked) == 1


def test_without_the_confirmation_setting_a_lost_download_destroys_the_pod(tmp_path):
    result, client, _, _ = _run(tmp_path, Behavior(download_fails_for=99),
                                safety={"confirm_before_destroy_on_download_error": False})
    assert client.pods == {} and result.outcome == "failed"


def test_a_pod_that_cannot_be_confirmed_destroyed_is_reported_loudly(tmp_path):
    client = FakeRunpod(terminate_fails=True)
    result, _, _, cfg = _run(tmp_path, client=client)
    assert not result.destruction_confirmed and any("COULD NOT BE CONFIRMED" in n for n in result.notes)
    assert read_records(Path(cfg.safety.audit_log))[0]["destruction_confirmed"] is False


def test_a_missing_token_fails_before_any_pod_exists(tmp_path):
    cfg = make_config(tmp_path)
    client = FakeRunpod()
    deps, _ = make_deps(tmp_path, client)
    deps.env = {}
    with pytest.raises(OrchestrationError):
        execute_run(cfg, deps)
    assert client.specs == [] and client.pods == {}


def test_the_staging_folder_with_the_encrypted_dataset_is_removed(tmp_path, monkeypatch):
    import tempfile
    made = []
    real = tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    _run(tmp_path)
    assert made and not any(os.path.exists(p) for p in made)


def test_a_run_that_stops_after_the_precache_ends_ok_without_a_lora_and_destroys_the_pod(tmp_path):
    cfg = make_config(tmp_path, stop_after="precache", container_disk_gb=100)
    client = FakeRunpod()
    deps, _ = make_deps(tmp_path, client)
    result = execute_run(cfg, deps)
    assert result.ok and result.destruction_confirmed and client.pods == {}
    assert result.received is not None
    assert not any(n.endswith(".safetensors") for n in result.received.files)
    assert "precache.log" in result.received.files


# ── regressions found in review ─────────────────────────────────────────────


def test_a_destination_that_already_holds_a_result_stops_the_run_before_any_pod_exists(tmp_path):
    cfg = make_config(tmp_path)
    dest = Path(cfg.output.dir) / cfg.run.name
    dest.mkdir()
    (dest / "old.safetensors").write_bytes(b"previous run")
    client = FakeRunpod()
    deps, _ = make_deps(tmp_path, client)
    with pytest.raises(OrchestrationError, match="already holds"):
        execute_run(cfg, deps)
    assert client.specs == [] and (dest / "old.safetensors").read_bytes() == b"previous run"


def test_the_watchdog_is_rearmed_when_the_entrypoint_starts_so_setup_time_cannot_eat_the_limit(tmp_path, monkeypatch):
    from feature_pipeline.orchestrator import run as runmod

    calls: list[tuple[str, float]] = []

    class Spy:
        def __init__(self, client, pod_id, seconds, *, poll_seconds=5.0):
            calls.append(("start", seconds))

        def start(self):
            return self

        def rearm(self, seconds):
            calls.append(("rearm", seconds))

        def cancel(self):
            calls.append(("cancel", 0.0))

    monkeypatch.setattr(runmod, "Watchdog", Spy)
    cfg = make_config(tmp_path, max_runtime_hours=2)
    deps, _ = make_deps(tmp_path, FakeRunpod())
    assert execute_run(cfg, deps).ok

    kinds = [k for k, _ in calls]
    assert kinds == ["start", "rearm", "rearm", "cancel"]
    limit = 2 * 3600
    assert calls[1][1] >= limit + 180 + 600  # the pod's own limit + trainer grace + room to seal and download
    assert calls[2][1] < calls[1][1]  # after the entrypoint, only a window to download
    assert calls[0][1] > 900  # setup is allowed to take at least the ready timeout


def test_a_kept_pod_says_what_it_costs_while_it_waits(tmp_path):
    kept, client, _, _ = _run(tmp_path, Behavior(download_fails_for=99))
    assert kept.outcome == "pod_kept" and any("$" in n and "/hour" in n for n in kept.notes)


def test_a_failed_bootstrap_reports_the_last_lines_it_printed(tmp_path):
    result, client, sessions, _ = _run(tmp_path, Behavior(bootstrap_exit=1))
    assert result.outcome == "error" and client.pods == {}
    assert any("bootstrap failed (exit 1)" in n for n in result.notes)


def test_download_on_failure_off_leaves_the_partial_result_on_the_pod(tmp_path):
    behavior = Behavior(train_exit=1)
    result, client, _, _ = _run(tmp_path, behavior, safety={"download_on_failure": False})
    assert result.outcome == "failed" and result.received is None and behavior.downloads == 0
    assert client.pods == {} and any("download_on_failure" in n for n in result.notes)


def _files_left(session):
    return sorted(p.relative_to(session.root).as_posix() for p in session.root.rglob("*") if p.is_file())


def test_after_a_good_run_the_pod_holds_nothing_of_the_dataset_or_the_result(tmp_path):
    result, _, sessions, _ = _run(tmp_path)
    assert result.ok
    session = sessions.sessions[0]
    assert session.commands[-1].startswith("rm -rf ")
    assert _files_left(session) == []


def test_a_result_that_did_not_arrive_keeps_its_sealed_copy_on_the_pod(tmp_path):
    result, _, sessions, _ = _run(tmp_path, Behavior(download_fails_for=99))
    assert result.outcome == "pod_kept"
    left = _files_left(sessions.sessions[0])
    assert "workspace/sealed/result.age" in left
    assert not any(p.startswith(("workspace/in/", "workspace/out/", "workspace/cache/", "shm/")) for p in left)


def test_a_pod_that_cannot_be_cleaned_is_reported(tmp_path):
    result, _, _, _ = _run(tmp_path, Behavior(cleanup_exit=1))
    assert result.ok
    assert any("could not be cleaned" in n for n in result.notes)


def test_the_map_back_to_the_original_names_stays_here_and_private(tmp_path):
    result, _, sessions, cfg = _run(tmp_path)
    names = Path(cfg.output.dir) / "t-001.names.json"
    assert json.loads(names.read_text()) == {"00001.png": "a.png", "00001.txt": "a.txt"}
    assert oct(names.stat().st_mode & 0o777) == "0o600"
    assert "a.png" not in sessions.sessions[0].stdin_seen[0]

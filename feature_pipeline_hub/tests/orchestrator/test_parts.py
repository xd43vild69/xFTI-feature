import json
import time
from pathlib import Path

import pytest

from feature_pipeline.cli.remote import main
from feature_pipeline.orchestrator import adapters, job
from feature_pipeline.orchestrator.audit import AuditRecord, append_record, read_records
from feature_pipeline.orchestrator.destroy import destroy_and_confirm
from feature_pipeline.orchestrator.interfaces import Pod
from feature_pipeline.orchestrator.plan import build_plan, format_plan
from feature_pipeline.orchestrator.sweep import sweep
from feature_pipeline.orchestrator.watchdog import Watchdog, enforce

from .helpers import FakeRunpod, make_config


def _client_with(*names):
    c = FakeRunpod()
    for i, n in enumerate(names):
        c.pods[f"p{i}"] = Pod(f"p{i}", n, "running")
    return c


# sweep
def test_sweep_only_touches_pods_this_tool_created():
    c = _client_with("xfti-a-1", "xfti-b-2", "my-notebook")
    listed = sweep(c, destroy=False)
    assert {p.name for p in listed.found} == {"xfti-a-1", "xfti-b-2"} and c.terminated == []
    done = sweep(c, destroy=True, sleep=lambda s: None)
    assert sorted(done.destroyed) == ["p0", "p1"] and set(c.pods) == {"p2"}


def test_sweep_reports_pods_it_could_not_destroy_and_can_skip_the_current_one():
    c = _client_with("xfti-a-1")
    c.terminate_fails = True
    assert sweep(c, destroy=True, attempts=2, sleep=lambda s: None).still_alive == ["p0"]
    assert sweep(c, destroy=False, exclude={"p0"}).found == []


def test_destroy_retries_after_a_provider_error():
    c = _client_with("xfti-a-1")
    calls = {"n": 0}
    real = c.terminate_pod

    def flaky(pid):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("502")
        real(pid)

    c.terminate_pod = flaky
    assert destroy_and_confirm(c, "p0", sleep=lambda s: None) and c.pods == {}


# watchdog
def test_enforce_destroys_at_the_deadline_and_not_before():
    c = _client_with("xfti-a-1")
    now = [0.0]

    def clock():
        return now[0]

    import threading

    class StepEvent(threading.Event):
        def wait(self, timeout=None):
            now[0] += timeout or 1
            return False

    assert enforce(c, "p0", 100.0, stop=StepEvent(), clock=clock, poll_seconds=30) is True
    assert now[0] >= 100.0 and c.pods == {}


def test_a_cancelled_watchdog_does_nothing():
    c = _client_with("xfti-a-1")
    w = Watchdog(c, "p0", 3600, poll_seconds=0.01).start()
    w.cancel()
    assert not w.fired and "p0" in c.pods


def test_a_real_watchdog_fires_after_its_time():
    c = _client_with("xfti-a-1")
    w = Watchdog(c, "p0", 0.05, poll_seconds=0.01).start()
    time.sleep(0.4)
    assert w.fired and c.pods == {}


# audit
def test_audit_records_are_closed_and_appended(tmp_path):
    path = tmp_path / "sub" / "a.jsonl"
    append_record(path, AuditRecord("r", "2026-12-18T00:00:00+00:00", "completed"))
    append_record(path, AuditRecord("r2", "2026-12-18T00:00:01+00:00", "failed", notes=["x"]))
    assert [r["run_name"] for r in read_records(path)] == ["r", "r2"]
    with pytest.raises(TypeError):
        AuditRecord("r", "t", "o", hf_token="x")  # type: ignore[call-arg]


# job
def test_job_has_no_paths_or_secrets_and_carries_the_training_settings(tmp_path):
    cfg = make_config(tmp_path)
    j = job.build_job(cfg, "digest123")
    for settings in (j["precache"], j["train"]):
        assert not {"model_id", "dataset_path", "cache_dir", "output_dir"} & set(settings)
    assert j["train"]["total_steps"] == 50 and j["train"]["low_vram_12gb"] is False
    assert j["hf_repos"] == {"base": "diffusers/LTX-2.3-Diffusers", "nf4": "AcademiaSD/LTX23_NF4"}
    assert j["check_env"] and j["min_download_mbps"] == 100.0 and j["dataset_digest"] == "digest123"
    assert "hf_token" not in j and "identity" not in j and "AGE-SECRET" not in json.dumps(j)


def test_job_needs_exactly_two_repos(tmp_path):
    cfg = make_config(tmp_path)
    bad = cfg.model_copy(update={"huggingface": cfg.huggingface.model_copy(update={"repos": ["only/one"]})})
    with pytest.raises(job.JobError):
        job.build_job(bad, "d")


def test_bootstrap_command_quotes_what_the_user_configured(tmp_path):
    cfg = make_config(tmp_path, torch_spec="torch==2.8.0 torchvision==0.23.0; rm -rf /",
                      torch_index="https://download.pytorch.org/whl/cu128")
    cmd = job.bootstrap_command(cfg)
    assert "'torch==2.8.0 torchvision==0.23.0; rm -rf /'" in cmd and "XFTI_TORCH_INDEX=" in cmd
    assert "XFTI_TORCH_SPEC" not in job.bootstrap_command(make_config(tmp_path))


def test_entrypoint_command_points_at_the_bundle_and_the_venv():
    cmd = job.entrypoint_command()
    assert "XFTI_WORKER_PYTHON=/workspace/venv/bin/python" in cmd and "PYTHONPATH=/opt/xfti/src" in cmd


def test_the_entrypoint_runs_with_the_venv_interpreter_that_has_huggingface_hub(tmp_path):
    # It downloads the models itself, and the bootstrap installs huggingface_hub into the venv only: a bare
    # `python3` (the system's) failed the first real run with ModuleNotFoundError.
    cmd = job.entrypoint_command()
    assert " /workspace/venv/bin/python -m feature_pipeline.pod.entrypoint" in cmd
    assert "python3" not in cmd
    assert "HF_HUB_DISABLE_PROGRESS_BARS=1" in cmd
    requirements = (Path(job.__file__).parents[3] / "pod_runtime" / "requirements.txt").read_text()
    assert "huggingface_hub==" in requirements


# plan and CLI
def test_plan_counts_the_upload_and_caps_the_cost(tmp_path):
    cfg = make_config(tmp_path, max_attempts=3, max_price_per_hour=2.0, max_runtime_hours=4)
    plan = build_plan(cfg)
    assert (plan.images, plan.captions) == (1, 1) and plan.max_cost == pytest.approx(24.0)
    text = format_plan(plan)
    assert "$24.00 at most" in text and "SECRET" not in text and "nothing has been created" in text


def test_dry_run_prints_the_plan_only_when_the_checks_pass(tmp_path, capsys, monkeypatch):
    from feature_pipeline.infrastructure import remote_checks
    monkeypatch.setattr(remote_checks.shutil, "which", lambda _: "/x")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setenv("HF_TOKEN", "t")
    cfg = make_config(tmp_path)
    cfg_path = tmp_path / "c.toml"
    from feature_pipeline.application.remote_init import render_config
    ssh = tmp_path / "ssh.key"
    ssh.write_text("k")
    ssh.chmod(0o600)
    cfg_path.write_text(render_config(cfg.model_copy(update={"training": cfg.training})))
    assert main(["dry-run", str(cfg_path), "--offline"]) == 0
    assert "Plan (nothing has been created)" in capsys.readouterr().out
    (tmp_path / "out").rmdir()
    assert main(["dry-run", str(cfg_path), "--offline"]) == 1
    assert "Plan (" not in capsys.readouterr().out


# adapters
def test_creating_pods_through_the_api_is_not_implemented_and_the_key_stays_hidden():
    client = adapters.RestRunpodClient("rpa_SECRETKEY")
    assert "SECRETKEY" not in repr(client)
    with pytest.raises(adapters.AdapterError, match="RunPod console"):
        client.create_pod(None)  # type: ignore[arg-type]


def test_job_and_plan_carry_stop_after(tmp_path):
    cfg = make_config(tmp_path, stop_after="precache", container_disk_gb=100)
    assert job.build_job(cfg, "d")["stop_after"] == "precache"
    assert job.build_job(make_config(tmp_path), "d")["stop_after"] == "full"
    text = format_plan(build_plan(cfg))
    assert "~64 GB" in text and "no training" in text
    assert "~107 GB" in format_plan(build_plan(make_config(tmp_path)))


def test_a_rearmed_watchdog_follows_the_new_deadline():
    c = _client_with("xfti-a-1")
    w = Watchdog(c, "p0", 3600, poll_seconds=0.01).start()
    w.rearm(0.05)  # shortened: it must now fire
    time.sleep(0.4)
    assert w.fired and c.pods == {}

    c2 = _client_with("xfti-a-1")
    w2 = Watchdog(c2, "p0", 0.1, poll_seconds=0.01).start()
    w2.rearm(3600)  # extended: it must not fire at the old deadline
    time.sleep(0.4)
    assert not w2.fired and "p0" in c2.pods
    w2.cancel()


def test_job_demands_ram_only_from_runs_that_train(tmp_path):
    assert job.build_job(make_config(tmp_path), "d")["min_ram_gb"] == 48.0
    short = make_config(tmp_path, stop_after="precache", container_disk_gb=100)
    assert job.build_job(short, "d")["min_ram_gb"] == 0

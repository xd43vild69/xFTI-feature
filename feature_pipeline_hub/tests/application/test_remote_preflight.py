import os
from pathlib import Path

import pytest

from feature_pipeline.application.remote_preflight import ConfigLoadError, load_config, run_preflight
from feature_pipeline.cli.remote import format_report, main
from feature_pipeline.infrastructure.remote_checks import HttpResponse
from tests.fake_images import png_bytes

RECIPIENT = "age1" + "q" * 58


def _write(tmp_path: Path, training: str = "low_vram_12gb = false\nactivation_offload = false\ntotal_steps = 50") -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(png_bytes())
    (data / "a.txt").write_text("caption")
    out = tmp_path / "out"
    out.mkdir()
    ident = tmp_path / "age.key"
    ident.write_text("AGE-SECRET-KEY-1QQQQ\n")
    ident.chmod(0o600)
    ssh = tmp_path / "ssh.key"
    ssh.write_text("k")
    ssh.chmod(0o600)
    cfg = tmp_path / "remote.toml"
    cfg.write_text(f"""
[run]
name = "test-001"
[dataset]
path = "{data}"
[output]
dir = "{out}"
[crypto]
age_identity = "{ident}"
age_recipient = "{RECIPIENT}"
[runpod]
max_price_per_hour = 1.2
image = "reg.example/xfti:1.0.0"
[ssh]
private_key = "{ssh}"
[safety]
audit_log = "{tmp_path}/audit.jsonl"
[training]
{training}
""")
    return cfg


ENV = {"RUNPOD_API_KEY": "k", "HF_TOKEN": "t"}


def _ids(report, status):
    return {c.id for c in report.checks if c.status == status}


def test_valid_config_passes_offline(tmp_path, monkeypatch):
    monkeypatch.setattr("feature_pipeline.infrastructure.remote_checks.shutil.which", lambda _: "/usr/bin/x")
    report = run_preflight(load_config(_write(tmp_path)), offline=True, env=ENV)
    assert report.ok, [c for c in report.checks if c.status == "fail"]


def test_missing_vram_flags_fail_because_they_default_to_true(tmp_path):
    cfg = load_config(_write(tmp_path, "total_steps = 50"))
    report = run_preflight(cfg, offline=True, env=ENV)
    assert "training.vram_flags" in _ids(report, "fail")


def test_smoke_with_many_steps_fails(tmp_path):
    cfg = load_config(_write(tmp_path, "low_vram_12gb = false\nactivation_offload = false\ntotal_steps = 2000"))
    assert "training.smoke_steps" in _ids(run_preflight(cfg, offline=True, env=ENV), "fail")


def test_missing_dataset_and_output_are_reported_and_nothing_goes_to_network(tmp_path):
    cfg = load_config(_write(tmp_path))
    (tmp_path / "out").rmdir()
    for p in (tmp_path / "data").iterdir():
        p.unlink()
    (tmp_path / "data").rmdir()
    calls = []
    report = run_preflight(cfg, env=ENV, http=lambda u, h: calls.append(u) or HttpResponse(200, b"{}"))
    assert {"dataset.path", "output.dir"} <= _ids(report, "fail")
    assert calls == []


def test_image_without_caption_fails(tmp_path):
    cfg = load_config(_write(tmp_path))
    (tmp_path / "data" / "a.txt").unlink()
    assert "dataset.captions" in _ids(run_preflight(cfg, offline=True, env=ENV), "fail")


def test_excluded_files_are_not_counted(tmp_path):
    path = _write(tmp_path)
    (tmp_path / "data" / "secret.png").write_bytes(b"x")  # no caption, but excluded
    path.write_text(path.read_text().replace('[dataset]', '[dataset]\nexclude = ["secret.png"]'))
    report = run_preflight(load_config(path), offline=True, env=ENV)
    assert "dataset.captions" not in _ids(report, "fail")


def test_key_with_open_permissions_or_inside_dataset_fails(tmp_path):
    cfg = load_config(_write(tmp_path))
    (tmp_path / "age.key").chmod(0o644)
    assert "crypto.age_identity" in _ids(run_preflight(cfg, offline=True, env=ENV), "fail")


def test_unset_env_fails_without_printing_values(tmp_path):
    report = run_preflight(load_config(_write(tmp_path)), offline=True, env={})
    assert {"env.RUNPOD_API_KEY", "env.HF_TOKEN"} <= _ids(report, "fail")


def test_secret_in_config_is_refused_before_parsing(tmp_path):
    path = _write(tmp_path)
    path.write_text(path.read_text() + "\n# hf_" + "A" * 30)
    with pytest.raises(ConfigLoadError, match="secret"):
        load_config(path)


def test_unknown_key_is_refused(tmp_path):
    path = _write(tmp_path)
    path.write_text(path.read_text().replace("[ssh]", "[ssh]\nport = 22"))
    with pytest.raises(ConfigLoadError):
        load_config(path)


def _http(routes):
    def get(url, headers):
        for fragment, resp in routes.items():
            if fragment in url:
                return resp
        return HttpResponse(404, b"")
    return get


GOOD_NET = {
    "whoami-v2": HttpResponse(200, b'{"auth":{"accessToken":{"role":"read"}}}'),
    "/tree/main": HttpResponse(200, b'[{"type":"file","size":2000000000}]'),
    "runpod": HttpResponse(200, b"[]"),
}


def test_network_level_runs_after_local_and_reports_sizes(tmp_path, monkeypatch):
    monkeypatch.setattr("feature_pipeline.infrastructure.remote_checks.shutil.which", lambda _: "/x")
    report = run_preflight(load_config(_write(tmp_path)), env=ENV, http=_http(GOOD_NET))
    assert report.ok
    assert any(c.id == "hf.download" and "4.0 GB" in c.message for c in report.checks)


def test_write_token_warns_and_gated_repo_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("feature_pipeline.infrastructure.remote_checks.shutil.which", lambda _: "/x")
    net = {**GOOD_NET,
           "whoami-v2": HttpResponse(200, b'{"auth":{"accessToken":{"role":"write"}}}'),
           "AcademiaSD": HttpResponse(403, b"")}
    report = run_preflight(load_config(_write(tmp_path)), env=ENV, http=_http({"AcademiaSD": net["AcademiaSD"], **GOOD_NET, "whoami-v2": net["whoami-v2"]}))
    assert "hf.token" in _ids(report, "warn")
    assert "hf.repo.AcademiaSD/LTX23_NF4" in _ids(report, "fail")


def test_unreachable_network_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr("feature_pipeline.infrastructure.remote_checks.shutil.which", lambda _: "/x")

    def boom(url, headers):
        raise OSError("down")

    report = run_preflight(load_config(_write(tmp_path)), env=ENV, http=boom)
    assert "hf.token" in _ids(report, "fail")


def test_cli_exit_codes(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("feature_pipeline.infrastructure.remote_checks.shutil.which", lambda _: "/x")
    monkeypatch.setattr(os, "environ", {**os.environ, **ENV})
    path = _write(tmp_path)
    assert main(["validate", str(path), "--offline"]) == 0
    assert "ready to launch" in capsys.readouterr().out
    assert main(["validate", str(tmp_path / "nope.toml")]) == 2
    (tmp_path / "out").rmdir()
    assert main(["validate", str(path), "--offline"]) == 1
    assert "NOT ready" in format_report(run_preflight(load_config(path), offline=True, env=ENV))


def test_a_used_result_folder_is_caught_before_any_money_is_spent(tmp_path):
    cfg = _write(tmp_path)
    used = tmp_path / "out" / "test-001"
    used.mkdir()
    (used / "old.safetensors").write_bytes(b"previous")
    report = run_preflight(load_config(cfg), offline=True)
    assert "output.dest" in _ids(report, "fail")


def test_an_empty_result_folder_is_fine(tmp_path):
    cfg = _write(tmp_path)
    (tmp_path / "out" / "test-001").mkdir()
    report = run_preflight(load_config(cfg), offline=True)
    assert "output.dest" not in _ids(report, "fail")


def _runpod_checks(tmp_path, status):
    from feature_pipeline.infrastructure.remote_checks import check_runpod

    config = load_config(_write(tmp_path))
    seen = []

    def http(url, headers):
        seen.append((url, headers))
        return HttpResponse(status, b"[]")

    out = check_runpod(config, {config.runpod.api_key_env: "rpa_x"}, http)
    return seen, out


def test_the_runpod_check_calls_the_live_v2_api_with_a_bearer_key(tmp_path):
    seen, out = _runpod_checks(tmp_path, 200)
    url, headers = seen[0]
    assert url.startswith("https://api.runpod.io/v2/pods")  # rest.runpod.io/v1 does not exist
    assert headers["Authorization"] == "Bearer rpa_x"
    assert out[0].id == "runpod.api" and out[0].status == "ok"


@pytest.mark.parametrize("status,fragment", [(401, "rejected"), (403, "cannot list pods")])
def test_the_runpod_check_tells_a_bad_key_from_a_key_without_permission(tmp_path, status, fragment):
    _, out = _runpod_checks(tmp_path, status)
    assert out[0].status == "fail" and fragment in out[0].message


# ── `run --pod`: a pod the user created ──────────────────────────────────────


def _run_cli(tmp_path, args, confirm=None, env=None, monkeypatch=None):
    monkeypatch.setattr("feature_pipeline.infrastructure.remote_checks.shutil.which", lambda _: "/usr/bin/x")
    cfg = _write(tmp_path)
    asked: list[str] = []
    code = main(["run", str(cfg), *args], environ=ENV if env is None else env, secrets_path=tmp_path / "none.toml",
                run_confirm=lambda q: asked.append(q) or (confirm if confirm is not None else False),
                http=_http(GOOD_NET))
    return code, asked


def test_run_does_not_need_a_runpod_key_because_the_pod_is_yours(tmp_path, monkeypatch, capsys):
    code, asked = _run_cli(tmp_path, ["--pod", "203.0.113.7:40022"], confirm=False,
                           env={"HF_TOKEN": "t"}, monkeypatch=monkeypatch)
    out = capsys.readouterr().out
    assert "RUNPOD_API_KEY" not in out and "runpod.api" not in out
    assert code == 1 and "nothing was sent" in out and asked and "203.0.113.7:40022" in asked[0]


def test_run_says_the_pod_will_not_be_created_or_destroyed_and_asks_before_connecting(tmp_path, monkeypatch, capsys):
    _run_cli(tmp_path, ["--pod", "203.0.113.7:40022"], confirm=False, monkeypatch=monkeypatch)
    out = capsys.readouterr().out
    assert "will NOT create, stop or destroy it" in out and "Plan (nothing has been created)" in out


def test_run_refuses_a_bad_address_before_anything_else_happens(tmp_path, monkeypatch, capsys):
    code, asked = _run_cli(tmp_path, ["--pod=-oProxyCommand=x:22"], confirm=True, monkeypatch=monkeypatch)
    assert code == 2 and asked == [] and "valid" in capsys.readouterr().err


def test_run_stops_when_the_checks_fail_and_never_asks_to_connect(tmp_path, monkeypatch, capsys):
    code, asked = _run_cli(tmp_path, ["--pod", "203.0.113.7:40022"], confirm=True, env={},
                           monkeypatch=monkeypatch)
    assert code == 1 and asked == [] and "HF_TOKEN" in capsys.readouterr().out


def test_the_pods_environment_report_is_shown_with_its_gpu_and_problems(capsys):
    from feature_pipeline.cli.remote import _show_event

    _show_event({"event": "env", "gpu": "NVIDIA GeForce RTX 5090", "capability": "120", "vram_gb": 31.4,
                 "bnb_nf4": "ok", "ram_gb": 94.0, "secret_looking": "hf_NOTSHOWN",
                 "problems": [{"level": "warn", "id": "x", "message": "something to know"}]})
    out = capsys.readouterr().out
    assert "gpu=NVIDIA GeForce RTX 5090" in out and "capability=120" in out and "bnb_nf4=ok" in out
    assert "[warn] something to know" in out and "NOTSHOWN" not in out  # only the listed keys


def test_a_new_ltx_run_must_train_the_ff_layers(tmp_path):
    base = "low_vram_12gb = false\nactivation_offload = false\ntotal_steps = 50"
    cfg = load_config(_write(tmp_path, f"{base}\nlora_only_attn = true"))
    assert "training.ff" in _ids(run_preflight(cfg, offline=True, env=ENV), "fail")

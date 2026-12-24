import subprocess
from pathlib import Path

import pytest

from feature_pipeline.application.remote_init import REMOTE_TRAINING, InitAborted, derive_recipient, run_init
from feature_pipeline.application.remote_preflight import load_config
from feature_pipeline.cli.remote import main

RECIPIENT = "age1" + "q" * 58


class Script:
    """Answers questions in order; a prompt with no answer left fails the test."""

    def __init__(self, answers, confirms=()):
        self.answers = list(answers)
        self.confirms = list(confirms)
        self.said: list[str] = []

    def ask(self, question, default=""):
        a = self.answers.pop(0)
        return default if a is None else a

    def confirm(self, question, default=False):
        return self.confirms.pop(0)

    def say(self, text):
        self.said.append(text)


KEYGEN_CALLS: list[list[str]] = []


def fake_run(args, **kw):
    if args[0] == "age-keygen" and "-o" in args:
        KEYGEN_CALLS.append(list(args))
        Path(args[args.index("-o") + 1]).write_text("AGE-SECRET-KEY-1QQQ\n")
        return subprocess.CompletedProcess(args, 0, "", "")
    if args[0] == "age-keygen" and args[1] == "-y":
        return subprocess.CompletedProcess(args, 0, RECIPIENT + "\n", "")
    return subprocess.CompletedProcess(args, 0, "", "")


def _answers(tmp_path, *, out="out", ident="age.key"):
    (tmp_path / "data").mkdir(exist_ok=True)
    return [
        "t-001", "smoke", str(tmp_path / "data"), str(tmp_path / out), str(tmp_path / ident),
        str(tmp_path / "ssh.key"), "reg/x:1.0.0", "1.2", "3", "RUNPOD_API_KEY", "HF_TOKEN",
    ]


def test_init_writes_a_config_that_loads_and_holds_no_secret(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    target = tmp_path / "remote.toml"
    run_init(Script(_answers(tmp_path)), target, which=lambda _: "/x", run=fake_run, advanced=True)
    config = load_config(target)  # also proves the writer and the reader agree
    assert config.runpod.max_runtime_hours == 3.0
    assert config.training == {"total_steps": 50, **REMOTE_TRAINING}
    assert "AGE-SECRET-KEY" not in target.read_text()
    assert oct(target.stat().st_mode & 0o777) == "0o600"


def test_missing_output_folder_is_created_only_when_confirmed(tmp_path):
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    answers = _answers(tmp_path)
    answers.insert(3, str(tmp_path / "out"))  # asked again after the refusal
    script = Script(answers, confirms=[False, True])
    run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=fake_run, advanced=True)
    assert (tmp_path / "out").is_dir()


def test_age_key_is_generated_when_missing_and_confirmed(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "ssh.key").write_text("k")
    cfg = tmp_path / "r.toml"
    run_init(Script(_answers(tmp_path, ident="new/age.key"), confirms=[True]), cfg,
             which=lambda _: "/x", run=fake_run, advanced=True)
    key = tmp_path / "new" / "age.key"
    assert key.is_file() and oct(key.stat().st_mode & 0o777) == "0o600"
    assert load_config(cfg).crypto.age_recipient == RECIPIENT


def test_invalid_answers_are_asked_again(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    answers = _answers(tmp_path)
    answers[6:7] = ["reg/x:latest", "reg/x:1.0.0"]  # 'latest' refused, then a pinned tag
    script = Script(answers)
    run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=fake_run, advanced=True)
    assert any("latest" in s for s in script.said)


def test_existing_file_is_not_overwritten_without_consent(tmp_path):
    target = tmp_path / "remote.toml"
    target.write_text("keep")
    with pytest.raises(InitAborted):
        run_init(Script([], confirms=[False]), target, which=lambda _: "/x", run=fake_run)
    assert target.read_text() == "keep"


def test_derive_recipient_fails_cleanly():
    bad = lambda args, **kw: subprocess.CompletedProcess(args, 1, "", "")  # noqa: E731
    with pytest.raises(ValueError):
        derive_recipient(Path("x"), bad)


def test_cli_init_needs_a_terminal(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert main(["init", str(tmp_path / "r.toml")]) == 2
    assert "interactive" in capsys.readouterr().err


def test_init_asks_age_for_a_classic_key(tmp_path):
    KEYGEN_CALLS.clear()
    from feature_pipeline.infrastructure.remote_package import run_keygen

    run_keygen(fake_run, "-o", str(tmp_path / "key.txt"))
    assert KEYGEN_CALLS == [["age-keygen", "-pq=false", "-o", str(tmp_path / "key.txt")]]


# ── the quick path: remembered answers and defaults ──────────────────────────

from datetime import datetime  # noqa: E402

from feature_pipeline.application.remote_init import (  # noqa: E402
    DEFAULT_HOURS,
    DEFAULT_IMAGE,
    load_defaults,
    save_defaults,
)

FIXED = lambda: datetime(2026, 12, 19, 14, 30)  # noqa: E731


def _home(tmp_path):
    """A stand-in for the user's folders, keys and remembered answers."""
    (tmp_path / "data").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    defaults = tmp_path / "xfti" / "defaults.toml"
    save_defaults(defaults, {"dataset_dir": str(tmp_path / "data"), "output_dir": str(tmp_path / "out"),
                             "age_identity": str(tmp_path / "age.key"), "ssh_key": str(tmp_path / "ssh.key")})
    return defaults


def test_with_everything_remembered_init_asks_nothing(tmp_path):
    defaults = _home(tmp_path)
    cfg = run_init(Script([]), tmp_path / "r.toml", which=lambda _: "/x", run=fake_run,
                   defaults_path=defaults, now=FIXED, ssh_fallbacks=())
    assert cfg.run.name == "run-20261219-1430"
    assert (cfg.run.mode, cfg.run.stop_after) == ("smoke", "precache")
    assert cfg.runpod.max_runtime_hours == DEFAULT_HOURS == 8.0
    assert cfg.runpod.image == DEFAULT_IMAGE and cfg.runpod.max_price_per_hour == 0.5
    assert cfg.runpod.container_disk_gb == 100
    assert (cfg.runpod.api_key_env, cfg.huggingface.token_env) == ("RUNPOD_API_KEY", "HF_TOKEN")
    load_config(tmp_path / "r.toml")  # the file it wrote is valid


def test_full_asks_for_a_real_run_with_the_bigger_disk_and_no_early_stop(tmp_path):
    defaults = _home(tmp_path)
    cfg = run_init(Script([]), tmp_path / "r.toml", which=lambda _: "/x", run=fake_run,
                   defaults_path=defaults, full=True, now=FIXED, ssh_fallbacks=())
    assert (cfg.run.mode, cfg.run.stop_after, cfg.runpod.container_disk_gb) == ("full", "full", 200)
    assert cfg.training["total_steps"] == 2500 and cfg.runpod.max_price_per_hour == 1.5


def test_the_first_time_it_asks_only_for_the_folders_and_remembers_them(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    defaults = tmp_path / "xfti" / "defaults.toml"
    script = Script([str(tmp_path / "data"), str(tmp_path / "out")], confirms=[True])  # folders only
    run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=fake_run, defaults_path=defaults,
             now=FIXED, ssh_fallbacks=(str(tmp_path / "ssh.key"),), age_key_default=str(tmp_path / "age.key"))
    saved = load_defaults(defaults)
    assert saved["dataset_dir"] == str(tmp_path / "data") and saved["output_dir"] == str(tmp_path / "out")
    assert oct(defaults.stat().st_mode & 0o777) == "0o600"
    assert "AGE-SECRET" not in defaults.read_text()


def test_a_remembered_folder_that_disappeared_is_asked_again(tmp_path):
    defaults = _home(tmp_path)
    (tmp_path / "out").rmdir()
    script = Script([str(tmp_path / "out")], confirms=[True])  # asked again, and offered to be created
    run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=fake_run, defaults_path=defaults,
             now=FIXED, ssh_fallbacks=())
    assert (tmp_path / "out").is_dir()


def test_flags_override_what_is_remembered(tmp_path):
    defaults = _home(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    cfg = run_init(Script([]), tmp_path / "r.toml", which=lambda _: "/x", run=fake_run, defaults_path=defaults,
                   dataset=str(other), now=FIXED, ssh_fallbacks=())
    assert cfg.dataset.path == str(other) and load_defaults(defaults)["dataset_dir"] == str(other)


def test_without_a_defaults_file_nothing_is_read_or_written(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    script = Script([str(tmp_path / "data"), str(tmp_path / "out"), str(tmp_path / "ssh.key")], confirms=[True])
    run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=fake_run, defaults_path=None,
             now=FIXED, ssh_fallbacks=(), age_key_default=str(tmp_path / "age.key"))
    assert not (tmp_path / "xfti").exists()


def test_a_post_quantum_key_file_is_reported_and_asked_about_instead_of_crashing(tmp_path):
    defaults = _home(tmp_path)

    def pq_run(args, **kw):
        if args[0] == "age-keygen" and "-y" in args:
            return subprocess.CompletedProcess(args, 0, "age1pq1" + "q" * 100 + "\n", "")
        return fake_run(args, **kw)

    script = Script([str(tmp_path / "age.key")])  # asked for the path, and the same file comes back
    script.answers.append(str(tmp_path / "age.key"))
    with pytest.raises(IndexError):  # the scripted prompter has no more answers: it looped, it did not crash
        run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=pq_run, defaults_path=defaults,
                 now=FIXED, ssh_fallbacks=())
    assert any("age-keygen -pq=false" in s for s in script.said)


def test_a_broken_defaults_file_counts_as_nothing_remembered(tmp_path):
    bad = tmp_path / "d.toml"
    bad.write_text("this is = = not toml")
    assert load_defaults(bad) == {} and load_defaults(tmp_path / "missing.toml") == {}


def test_the_check_at_the_end_of_init_finds_tokens_kept_with_secrets_set(tmp_path, capsys, monkeypatch):
    from feature_pipeline.cli.remote import main
    from feature_pipeline.infrastructure.remote_secrets import save_secret

    monkeypatch.setattr("feature_pipeline.infrastructure.remote_checks.shutil.which", lambda _: "/usr/bin/x")
    monkeypatch.setattr("feature_pipeline.application.remote_init.subprocess.run", fake_run)  # no real age here
    defaults = _home(tmp_path)
    monkeypatch.setattr("feature_pipeline.cli.remote.DEFAULTS_FILE", defaults)
    secrets = tmp_path / "s.toml"
    save_secret(secrets, "HF_TOKEN", "hf_" + "a" * 30)
    save_secret(secrets, "RUNPOD_API_KEY", "rpa_" + "c" * 30)
    code = main(["init", str(tmp_path / "r.toml")], prompter=Script([]), environ={}, secrets_path=secrets)
    out = capsys.readouterr().out
    assert code == 0 and "env.HF_TOKEN: HF_TOKEN is set" in out and "[FAIL] env." not in out


def test_the_ltx_template_keeps_gradient_checkpointing_on():
    # Without it 1024^2 at rank 64 with FF needs ~30 GB of activations alone: over 32 GB with the base.
    assert REMOTE_TRAINING["gradient_checkpointing"] is True
    assert REMOTE_TRAINING["lora_only_attn"] is False

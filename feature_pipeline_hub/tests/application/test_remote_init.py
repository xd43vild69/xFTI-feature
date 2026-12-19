import subprocess
from pathlib import Path

import pytest

from feature_pipeline.application.remote_init import InitAborted, derive_recipient, run_init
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
    run_init(Script(_answers(tmp_path)), target, which=lambda _: "/x", run=fake_run)
    config = load_config(target)  # also proves the writer and the reader agree
    assert config.runpod.max_runtime_hours == 3.0
    assert config.training == {"total_steps": 50, "low_vram_12gb": False, "activation_offload": False}
    assert "AGE-SECRET-KEY" not in target.read_text()
    assert oct(target.stat().st_mode & 0o777) == "0o600"


def test_missing_output_folder_is_created_only_when_confirmed(tmp_path):
    (tmp_path / "age.key").write_text("AGE-SECRET-KEY-1QQQ\n")
    (tmp_path / "ssh.key").write_text("k")
    answers = _answers(tmp_path)
    answers.insert(3, str(tmp_path / "out"))  # asked again after the refusal
    script = Script(answers, confirms=[False, True])
    run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=fake_run)
    assert (tmp_path / "out").is_dir()


def test_age_key_is_generated_when_missing_and_confirmed(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "ssh.key").write_text("k")
    cfg = tmp_path / "r.toml"
    run_init(Script(_answers(tmp_path, ident="new/age.key"), confirms=[True]), cfg,
             which=lambda _: "/x", run=fake_run)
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
    run_init(script, tmp_path / "r.toml", which=lambda _: "/x", run=fake_run)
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

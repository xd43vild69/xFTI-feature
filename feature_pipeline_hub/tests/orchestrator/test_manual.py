"""A pod the user created: the run uses it, and nothing in here may stop or destroy it."""

import stat

import pytest

from feature_pipeline.orchestrator.adapters import (
    AdapterError,
    ManualPodClient,
    OpenSshSessionFactory,
    parse_pod_address,
)
from feature_pipeline.orchestrator.audit import read_records
from feature_pipeline.orchestrator.interfaces import Pod
from feature_pipeline.orchestrator.run import execute_run

from .helpers import Behavior, make_config, make_deps


def _manual(tmp_path, behavior=None, **cfg):
    config = make_config(tmp_path, **cfg)
    client = ManualPodClient("203.0.113.7", 40022)
    deps, sessions = make_deps(tmp_path, client, behavior, manage_pods=False)
    return execute_run(config, deps), client, sessions, config


def test_a_manual_run_returns_the_lora_and_says_the_pod_is_still_running(tmp_path):
    result, client, sessions, config = _manual(tmp_path)
    assert result.ok and result.left_running == ["manual:203.0.113.7:40022"]
    assert not result.destruction_confirmed and result.kept_pod is None
    assert any("STILL RUNNING" in n for n in result.notes)
    record = read_records(__import__("pathlib").Path(config.safety.audit_log))[0]
    assert record["pod_destroyed"] is False and record["destruction_confirmed"] is False


def test_the_manual_client_refuses_to_destroy_anything(tmp_path):
    client = ManualPodClient("203.0.113.7", 40022)
    with pytest.raises(AdapterError, match="destroy it in the RunPod console"):
        client.terminate_pod("manual:203.0.113.7:40022")


@pytest.mark.parametrize("behavior", [Behavior(exit_codes={}, bootstrap_exit=1), Behavior(upload_error=True)])
def test_a_failed_manual_run_still_leaves_the_pod_alone_and_does_not_retry(tmp_path, behavior):
    result, client, sessions, _ = _manual(tmp_path, behavior, max_attempts=2)
    assert not result.ok and len(result.pod_ids) == 1  # one attempt: another pod cannot be conjured
    assert result.left_running and any("STILL RUNNING" in n for n in result.notes)
    assert client.get_pod("manual:203.0.113.7:40022") is not None


def test_a_result_that_cannot_be_downloaded_is_not_followed_by_a_destroy_question(tmp_path):
    asked = []
    config = make_config(tmp_path)
    client = ManualPodClient("203.0.113.7", 40022)
    deps, _ = make_deps(tmp_path, client, Behavior(download_fails_for=99), manage_pods=False,
                        confirm=lambda q: asked.append(q) or True)
    result = execute_run(config, deps)
    assert not result.ok and asked == [] and result.left_running


@pytest.mark.parametrize("text,expected", [("203.0.113.7:40022", ("203.0.113.7", 40022)),
                                          ("  pod.example.com:22 ", ("pod.example.com", 22))])
def test_addresses_are_host_and_port(text, expected):
    assert parse_pod_address(text) == expected


@pytest.mark.parametrize("bad", ["", "nohost", "host:", "host:abc", "host:0", "host:70000", ":22",
                                 "-oProxyCommand=x:22", "a b:22", "host;rm:22", "root@host:22"])
def test_malformed_or_option_like_addresses_are_refused(bad):
    with pytest.raises(AdapterError):
        parse_pod_address(bad)


# ── the SSH adapter, against a stand-in `ssh` that runs the command locally ───


def _fake_ssh(tmp_path, log=None):
    script = tmp_path / "fakessh"
    record = f'printf "%s\\n" "$@" > {log}\n' if log else ""
    script.write_text(
        "#!/bin/bash\n" + record +
        'while [ $# -gt 0 ]; do case "$1" in -i|-p|-o) shift 2;; root@*) shift; break;; *) shift;; esac; done\n'
        'exec bash -c "$1"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def _session(tmp_path, log=None):
    key = tmp_path / "k"
    key.write_text("x")
    factory = OpenSshSessionFactory(key, ssh=_fake_ssh(tmp_path, log))
    return factory, factory.open(Pod("p", "n", "running", "203.0.113.7", 40022))


def test_commands_stream_their_lines_and_return_the_exit_code(tmp_path):
    _, session = _session(tmp_path)
    lines: list[str] = []
    assert session.run("echo one; echo two; exit 3", on_line=lines.append) == 3
    assert lines == ["one", "two"]


def test_the_envelope_goes_through_stdin_and_never_through_the_command_line(tmp_path):
    log = tmp_path / "argv.txt"
    _, session = _session(tmp_path, log)
    lines: list[str] = []
    session.run("cat", stdin_text="TOP-SECRET-ENVELOPE\n", on_line=lines.append)
    assert lines == ["TOP-SECRET-ENVELOPE"]
    assert "TOP-SECRET-ENVELOPE" not in log.read_text()


def test_ssh_is_run_with_a_pinned_throwaway_host_key_and_no_prompts(tmp_path):
    log = tmp_path / "argv.txt"
    _session(tmp_path, log)
    argv = log.read_text()
    for expected in ("IdentitiesOnly=yes", "BatchMode=yes", "StrictHostKeyChecking=accept-new",
                     "GlobalKnownHostsFile=/dev/null", "root@203.0.113.7"):
        assert expected in argv
    assert "UserKnownHostsFile=" in argv and "/.ssh/known_hosts" not in argv  # never the user's own file


def test_files_move_both_ways_and_a_failed_download_leaves_no_partial_file(tmp_path):
    _, session = _session(tmp_path)
    src, dst, back = tmp_path / "a.bin", tmp_path / "remote.bin", tmp_path / "b.bin"
    src.write_bytes(bytes(range(256)) * 100)
    session.upload(src, str(dst))
    assert dst.read_bytes() == src.read_bytes()
    session.download(str(dst), back)
    assert back.read_bytes() == src.read_bytes()
    with pytest.raises(OSError):
        session.download(str(tmp_path / "missing.bin"), tmp_path / "never.bin")
    assert not (tmp_path / "never.bin").exists() and not (tmp_path / "never.bin.part").exists()


def test_paths_with_spaces_and_quotes_are_not_interpreted_by_the_remote_shell(tmp_path):
    _, session = _session(tmp_path)
    src = tmp_path / "in.bin"
    src.write_bytes(b"x")
    target = tmp_path / "it's a $(touch pwned) file"
    session.upload(src, str(target))
    assert target.read_bytes() == b"x" and not (tmp_path / "pwned").exists()


def test_a_login_failure_says_what_to_check_without_naming_any_secret(tmp_path):
    key = tmp_path / "k"
    key.write_text("x")
    bad = tmp_path / "failssh"
    bad.write_text("#!/bin/bash\nexit 255\n")
    bad.chmod(0o755)
    with pytest.raises(OSError, match="ssh-add"):
        OpenSshSessionFactory(key, ssh=str(bad)).open(Pod("p", "n", "running", "203.0.113.7", 40022))


# ── reading the pod's output ─────────────────────────────────────────────────

from feature_pipeline.orchestrator.run import parse_event_line  # noqa: E402


@pytest.mark.parametrize("line,name", [
    ('{"event": "phase", "name": "precache"}', "phase"),
    ('  {"event": "probe", "mbps": 12.5}  ', "probe"),
    ('Fetching 40 files: 100%|██████████| 40/40\r{"event": "phase", "name": "precache"}', "phase"),
    ('\r 37%|███▋      | 3/8 [00:01<00:02]\r\r{"event": "stopped", "after": "precache"}', "stopped"),
])
def test_an_event_is_found_even_with_a_progress_bar_glued_in_front(line, name):
    assert parse_event_line(line)["event"] == name  # type: ignore[index]


@pytest.mark.parametrize("name,fields", [
    ("env", {"gpu": "x", "bnb_nf4": "ok", "problems": [{"level": "warn"}]}),
    ("probe", {"mbps": 100.0, "bytes": 5}),
    ("stopped", {"after": "precache"}),
])
def test_events_whose_keys_sort_before_event_are_found_as_the_pod_really_writes_them(name, fields):
    # The pod dumps with sort_keys=True: for these, "event" is not the first key of the object.
    import json

    line = json.dumps({"event": name, **fields}, sort_keys=True)
    assert not line.startswith('{"event"')
    assert parse_event_line(line)["event"] == name  # type: ignore[index]
    assert parse_event_line("\r 42%|████| 1/2\r" + line)["event"] == name  # type: ignore[index]


@pytest.mark.parametrize("line", ["", "plain text", "{not json", '{"event": broken', '["event"]', "100%|███| 3/3"])
def test_output_that_is_not_an_event_is_ignored(line):
    assert parse_event_line(line) is None

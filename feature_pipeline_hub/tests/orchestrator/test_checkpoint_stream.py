"""LoRAs fetched while the pod trains: the pod seals each finished one, the orchestrator verifies it."""

import json
from pathlib import Path

from feature_pipeline.infrastructure.remote_output import seal_weights, weights_complete
from feature_pipeline.orchestrator.checkpoints import CheckpointFetcher
from feature_pipeline.orchestrator.run import execute_run
from feature_pipeline.pod.checkpoint_ship import CheckpointShipper

from .helpers import RECIPIENT, Behavior, FakeRunpod, make_config, make_deps, plain_decrypt, plain_encrypt, safetensors_bytes

CKPTS = [("LTX23_x_step_200.safetensors", b"A" * 64), ("LTX23_x_step_400.safetensors", b"B" * 64)]


def _run(tmp_path, behavior=None, **cfg_kw):
    cfg = make_config(tmp_path)
    if cfg_kw:
        cfg = cfg.model_copy(update={"output": cfg.output.model_copy(update=cfg_kw)})
    deps, sessions = make_deps(tmp_path, FakeRunpod(), behavior)
    return execute_run(cfg, deps), cfg, sessions


def test_checkpoints_sealed_during_training_arrive_verified_beside_the_final_result(tmp_path):
    result, cfg, _ = _run(tmp_path, Behavior(checkpoints=CKPTS))
    assert result.ok
    root = Path(cfg.output.dir) / "t-001.checkpoints"
    assert sorted(p.name for p in root.iterdir()) == ["0001", "0002"]
    # Which index each got follows the files' modification times, so look at the set, not the order.
    fetched = {f.name: f.read_bytes() for d in root.iterdir() for f in d.iterdir()}
    assert fetched == {name: safetensors_bytes(payload) for name, payload in CKPTS}
    # The final result is untouched by all this and still holds everything.
    assert {CKPTS[0][0], CKPTS[1][0], "lora_final.safetensors"} <= set(result.received.files)
    assert any("2 LoRA checkpoint(s) were downloaded during training" in n for n in result.notes)


def test_a_checkpoint_that_cannot_be_fetched_is_a_note_and_the_run_still_completes(tmp_path):
    # download_attempts is 2: the checkpoint's two tries fail, the final result's first one succeeds.
    result, cfg, _ = _run(tmp_path, Behavior(checkpoints=CKPTS[:1], download_fails_for=2))
    assert result.ok
    assert any("checkpoint 1 could not be downloaded" in n for n in result.notes)
    assert not (Path(cfg.output.dir) / "t-001.checkpoints" / "0001").exists()


def test_a_corrupted_checkpoint_download_is_rejected_not_kept(tmp_path):
    result, cfg, _ = _run(tmp_path, Behavior(checkpoints=CKPTS[:1], corrupt_download=True))
    root = Path(cfg.output.dir) / "t-001.checkpoints"
    assert not root.exists() or not any(root.iterdir())
    assert any("checkpoint 1" in n for n in result.notes)


def test_streaming_can_be_turned_off(tmp_path):
    behavior = Behavior(checkpoints=CKPTS)
    result, cfg, sessions = _run(tmp_path, behavior, stream_checkpoints=False)
    assert result.ok
    assert not (Path(cfg.output.dir) / "t-001.checkpoints").exists()
    assert json.loads(sessions.sessions[0].stdin_seen[0])["job"]["stream_checkpoints"] is False


# ── pod side ────────────────────────────────────────────────────────────────


def _shipper(tmp_path, events):
    out, sealed = tmp_path / "out", tmp_path / "sealed"
    out.mkdir(exist_ok=True)
    return out, CheckpointShipper(out, sealed, RECIPIENT, lambda name, **kw: events.append((name, kw)),
                                  encryptor=plain_encrypt, poll_seconds=0.01)


def test_weights_complete_rejects_a_file_still_being_written(tmp_path):
    whole = safetensors_bytes(b"x" * 100)
    f = tmp_path / "a.safetensors"
    f.write_bytes(whole)
    assert weights_complete(f)
    f.write_bytes(whole[:-1])
    assert not weights_complete(f)
    f.write_bytes(whole[:5])
    assert not weights_complete(f)
    f.write_bytes(b"LORA-WEIGHTS" * 100)
    assert not weights_complete(f)


def test_a_new_file_needs_two_looks_but_the_final_flush_needs_one(tmp_path):
    events: list = []
    out, shipper = _shipper(tmp_path, events)
    (out / "a.safetensors").write_bytes(safetensors_bytes())
    shipper.scan()
    assert events == []  # first look: is it still the same next time?
    shipper.scan()
    assert [e[0] for e in events] == ["checkpoint_sealed"]
    (out / "b.safetensors").write_bytes(safetensors_bytes(b"y" * 8))
    shipper.scan(final=True)
    assert [e[0] for e in events] == ["checkpoint_sealed", "checkpoint_sealed"]
    shipper.scan(final=True)
    assert len(events) == 2  # nothing is sealed twice


def test_a_file_that_changes_between_looks_is_not_sealed_until_it_settles(tmp_path):
    events: list = []
    out, shipper = _shipper(tmp_path, events)
    f = out / "a.safetensors"
    f.write_bytes(safetensors_bytes(b"1" * 8))
    shipper.scan()
    f.write_bytes(safetensors_bytes(b"2" * 16))
    shipper.scan()
    assert events == []
    shipper.scan()
    assert len(events) == 1


def test_events_carry_no_trainer_filename_and_the_sealed_name_is_fixed_shape(tmp_path):
    events: list = []
    out, shipper = _shipper(tmp_path, events)
    (out / "LTX23_secret-project_step_200.safetensors").write_bytes(safetensors_bytes())
    shipper.scan(final=True)
    assert "secret-project" not in json.dumps(events)
    assert events[0][1]["report"]["file"] == "ckpt-0001.age"


def test_a_sealing_failure_is_an_event_not_an_exception(tmp_path):
    events: list = []
    out, shipper = _shipper(tmp_path, events)
    shipper._encryptor = lambda recipient, dest: (_ for _ in ()).throw(RuntimeError("age blew up"))  # type: ignore[assignment]
    (out / "a.safetensors").write_bytes(safetensors_bytes())
    shipper.scan(final=True)
    assert [e[0] for e in events] == ["checkpoint_seal_failed"]


def test_stale_sealed_checkpoints_from_an_earlier_run_are_cleared(tmp_path):
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "ckpt-0007.age").write_bytes(b"old")
    (sealed / "result.age").write_bytes(b"keep")
    _shipper(tmp_path, [])
    assert not (sealed / "ckpt-0007.age").exists() and (sealed / "result.age").exists()


def test_the_thread_ships_while_running_and_stop_flushes_the_rest(tmp_path):
    events: list = []
    out, shipper = _shipper(tmp_path, events)
    (out / "a.safetensors").write_bytes(safetensors_bytes())
    shipper.start()
    (out / "b.safetensors").write_bytes(safetensors_bytes(b"z" * 8))
    shipper.stop()
    assert sorted(e[1]["index"] for e in events) == [1, 2]


# ── orchestrator side ───────────────────────────────────────────────────────


class _Session:
    def __init__(self):
        self.asked: list[str] = []

    def download(self, remote, local):
        self.asked.append(remote)
        raise OSError("must not be reached")


def test_the_fetcher_never_requests_a_path_the_pod_made_up(tmp_path):
    session = _Session()
    fetcher = CheckpointFetcher(session, tmp_path / "id", tmp_path / "root", tmp_path, plain_decrypt)  # type: ignore[arg-type]
    for name in ("../../etc/passwd", "result.age", "ckpt-1.age", "ckpt-0001.age/../x"):
        fetcher.submit({"event": "checkpoint_sealed", "index": 1,
                        "report": {"file": name, "size": 1, "sha256": "0", "manifest_digest": "0", "file_count": 1}})
    fetcher.close()
    assert session.asked == []
    assert len(fetcher.problems) == 4


def test_a_malformed_announcement_is_ignored_not_fatal(tmp_path):
    fetcher = CheckpointFetcher(_Session(), tmp_path / "id", tmp_path / "root", tmp_path, plain_decrypt)  # type: ignore[arg-type]
    fetcher.submit({"event": "checkpoint_sealed", "index": "x", "report": 3})
    fetcher.submit({"event": "other"})
    fetcher.close()
    assert len(fetcher.problems) == 1

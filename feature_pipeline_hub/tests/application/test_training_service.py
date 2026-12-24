import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from feature_pipeline.application import training_service
from feature_pipeline.infrastructure import training_repository as repo
from feature_pipeline.infrastructure.database import get_connection
from feature_pipeline.infrastructure.training_runner import TrainingEnvironment

SUCCESSFUL_PRECACHE = """
import json, os
settings = json.load(open(os.environ["PRECACHE_SETTINGS_PATH"]))
assert settings["trigger_word"] == "sks_test"
print("Pre-caching finished! 2 encoded, 0 reused, VRAM freed", flush=True)
"""

FAILING_PRECACHE = """
print("something went wrong before finishing", flush=True)
"""

HANGING_PRECACHE = """
import time
time.sleep(30)
"""

STUB_TRAIN = """
import json, os
settings = json.load(open(os.environ["TRAIN_SETTINGS_PATH"]))
print(f"training with total_steps={settings['total_steps']}", flush=True)
"""


@pytest.fixture
def conn(tmp_path):
    connection = get_connection(str(tmp_path / "test.db"))
    yield connection
    connection.close()


@pytest.fixture
def fake_model_dir(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    model = runtime / "model"
    for part in ("transformer", "text_encoder", "vae"):
        (model / part).mkdir(parents=True)
    (model / "model_index.json").write_text("{}", encoding="utf-8")
    ltx = runtime / "LTX23-NF4"
    ltx.mkdir(parents=True)
    (ltx / "model_index.json").write_text("{}", encoding="utf-8")
    (ltx / "index.json").write_text("{}", encoding="utf-8")
    (runtime / "venv" / "bin").mkdir(parents=True)
    (runtime / "venv" / "bin" / "python").symlink_to(sys.executable)
    monkeypatch.setenv("FTI_TRAINING_RUNTIME_DIR", str(runtime))
    return runtime


def _write_stub(tmp_path: Path, script: str) -> Path:
    path = tmp_path / f"stub_{abs(hash(script))}.py"
    path.write_text(script)
    return path


def test_start_training_runs_precache_then_launches_train(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))

    training_run_id = training_service.start_training(
        conn,
        dataset_run_id="run-1",
        dataset_name="my_concept",
        trigger_word="sks_test",
        config=training_service.TrainingConfig(total_steps=20),
    )

    train_run = repo.get_training_run(conn, training_run_id)
    assert train_run.kind == "train"
    assert train_run.status == "running"
    assert train_run.config["total_steps"] == 20
    assert train_run.config["checkpoint_prefix"] == "my_concept"

    all_runs = repo.list_training_runs(conn, dataset_run_id="run-1")
    assert sorted(r.kind for r in all_runs) == ["precache", "train"]
    precache_run = next(r for r in all_runs if r.kind == "precache")
    assert precache_run.status == "completed"

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(train_run.pid, grace_period_seconds=1)


def test_checkpoint_name_overrides_dataset_name_in_checkpoint_prefix(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))

    training_run_id = training_service.start_training(
        conn,
        dataset_run_id="run-1",
        dataset_name="my_concept",
        trigger_word="sks_test",
        config=training_service.TrainingConfig(total_steps=20, checkpoint_name="custom_name"),
    )

    train_run = repo.get_training_run(conn, training_run_id)
    assert train_run.config["checkpoint_prefix"] == "custom_name"
    assert "checkpoint_name" not in train_run.config

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(train_run.pid, grace_period_seconds=1)


def test_advanced_hyperparameters_flow_through_to_the_persisted_config(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    """warmup/scheduler/timestep-weighting/noise/caption-dropout used to fall
    through silently to the worker's own defaults because TrainingConfig didn't
    carry them — this confirms they now reach the launched worker's settings."""
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))

    training_run_id = training_service.start_training(
        conn,
        dataset_run_id="run-1",
        dataset_name="my_concept",
        trigger_word="sks_test",
        config=training_service.TrainingConfig(
            total_steps=20,
            warmup_steps=150,
            lr_scheduler="cosine_with_restarts",
            lr_num_cycles=2,
            timestep_weighting="bell",
            noise_offset=0.05,
            caption_dropout_rate=0.05,
        ),
    )

    train_run = repo.get_training_run(conn, training_run_id)
    assert train_run.config["warmup_steps"] == 150
    assert train_run.config["lr_scheduler"] == "cosine_with_restarts"
    assert train_run.config["lr_num_cycles"] == 2
    assert train_run.config["timestep_weighting"] == "bell"
    assert train_run.config["noise_offset"] == 0.05
    assert train_run.config["caption_dropout_rate"] == 0.05

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(train_run.pid, grace_period_seconds=1)


def test_an_invalid_timestep_weighting_is_rejected_instead_of_silently_falling_back():
    """Krea2's own resolver would silently fall back to 'none' on an unknown choice
    (e.g. a typo'd 'snr', which isn't implemented) — TrainingConfig must reject it
    at build time instead, in the UI thread, before a worker ever launches."""
    with pytest.raises(ValidationError):
        training_service.TrainingConfig(timestep_weighting="snr")


def test_an_invalid_lr_scheduler_is_rejected():
    with pytest.raises(ValidationError):
        training_service.TrainingConfig(lr_scheduler="warm_restarts")


def test_a_failing_precache_raises_and_never_launches_train(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, FAILING_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))

    with pytest.raises(training_service.PrecacheFailed):
        training_service.start_training(
            conn,
            dataset_run_id="run-1",
            dataset_name="my_concept",
            trigger_word="sks_test",
            config=training_service.TrainingConfig(),
        )

    runs = repo.list_training_runs(conn, dataset_run_id="run-1")
    assert [r.kind for r in runs] == ["precache"]
    assert runs[0].status == "failed"


def test_a_hanging_precache_times_out(conn, fake_model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, HANGING_PRECACHE)
    )
    monkeypatch.setattr(training_service, "PRECACHE_TIMEOUT_SECONDS", 0.5)

    with pytest.raises(training_service.PrecacheFailed, match="did not finish"):
        training_service.start_training(
            conn,
            dataset_run_id="run-1",
            dataset_name="my_concept",
            trigger_word="sks",
            config=training_service.TrainingConfig(),
        )

    runs = repo.list_training_runs(conn, dataset_run_id="run-1")
    assert runs[0].status == "failed"


def test_precache_telemetry_is_captured_when_the_worker_emits_it(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    """workers/_telemetry.py prints one more JSON line after the vendored
    script's own output; start_training should pick it up as duration/cost."""
    telemetry_line = (
        SUCCESSFUL_PRECACHE
        + '\nimport json as _j\n'
        'print(_j.dumps({"event": "worker_finished", "worker": "precache", '
        '"duration_seconds": 3.5, "gpu_seconds": 3.5}), flush=True)\n'
    )
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, telemetry_line)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))
    monkeypatch.setenv("FTI_GPU_HOURLY_RATE", "1.0")

    training_run_id = training_service.start_training(
        conn,
        dataset_run_id="run-1",
        dataset_name="my_concept",
        trigger_word="sks_test",
        config=training_service.TrainingConfig(total_steps=20),
    )

    from feature_pipeline.infrastructure import training_runner

    train_run = repo.get_training_run(conn, training_run_id)
    training_runner.stop_process(train_run.pid, grace_period_seconds=1)

    precache_run = next(
        r for r in repo.list_training_runs(conn, dataset_run_id="run-1") if r.kind == "precache"
    )
    assert precache_run.status == "completed"
    assert precache_run.duration_seconds == 3.5
    assert precache_run.gpu_seconds == 3.5
    assert precache_run.cost_estimate == round(3.5 / 3600, 4)


def test_finalize_dead_run_uses_the_lifecycle_event_when_present(conn, tmp_path, monkeypatch):
    monkeypatch.setenv("FTI_GPU_HOURLY_RATE", "3.6")  # $3.6/hour == $0.001/second
    log_path = tmp_path / "log.txt"
    log_path.write_text(
        '{"event": "worker_finished", "worker": "train", "duration_seconds": 100.0, '
        '"gpu_seconds": 100.0}\n'
    )
    training_run_id = repo.create_training_run(
        conn, dataset_run_id="r1", kind="train", pid=99999, log_path=str(log_path), config={}
    )
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="failed")

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.status == "completed"
    assert updated.duration_seconds == 100.0
    assert updated.cost_estimate == pytest.approx(0.1)


def test_finalize_dead_run_reports_the_workers_own_error(conn, tmp_path):
    log_path = tmp_path / "log.txt"
    log_path.write_text('{"event": "worker_failed", "worker": "train", "error": "CUDA OOM"}\n')
    training_run_id = repo.create_training_run(
        conn, dataset_run_id="r1", kind="train", pid=99999, log_path=str(log_path), config={}
    )
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="completed")

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.status == "failed"
    assert updated.error_message == "CUDA OOM"


def test_finalize_dead_run_falls_back_without_a_lifecycle_event(conn, tmp_path):
    """A process that died too hard to print anything (killed, crash) — falls
    back to the caller's status instead of claiming telemetry that doesn't exist."""
    log_path = tmp_path / "log.txt"
    log_path.write_text("some free-text log output, no JSON at all\n")
    training_run_id = repo.create_training_run(
        conn, dataset_run_id="r1", kind="train", pid=99999, log_path=str(log_path), config={}
    )
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="failed")

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.status == "failed"
    assert updated.duration_seconds is None


TRAIN_LOG_HEADER = (
    "step,update,epoch,loss,loss_avg,grad_norm,lr,sigma,bucket_h,bucket_w,secs,vram_peak_gb"
)


def _write_train_log(output_dir: Path, steps) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [TRAIN_LOG_HEADER] + [
        f"{step},{step // 4},1,0.100000,0.100000,1.0000,1.000e-04,0.5000,64,64,0.500,8.00"
        for step in steps
    ]
    (output_dir / "train_log.csv").write_text("\n".join(rows) + "\n")


def _train_run_with_log(conn, tmp_path, steps, *, log_name="log.txt"):
    output_dir = tmp_path / "checkpoints"
    if steps is not None:
        _write_train_log(output_dir, steps)
    log_path = tmp_path / log_name
    log_path.touch()
    training_run_id = repo.create_training_run(
        conn, dataset_run_id="r1", kind="train", pid=99999,
        log_path=str(log_path), config={"output_dir": str(output_dir), "total_steps": 1200},
    )
    return training_run_id, log_path, output_dir


def test_read_train_log_summary_ignores_a_precache_run(conn, tmp_path):
    # precache_status finalizes pre-cache rows through the same path, and those have
    # no output_dir — the legacy fallback would point at an unrelated directory.
    _write_train_log(tmp_path / "checkpoints", [4, 8])
    training_run_id = repo.create_training_run(
        conn, dataset_run_id="r1", kind="precache", pid=1,
        log_path=str(tmp_path / "log.txt"), config={"output_dir": str(tmp_path / "checkpoints")},
    )

    run = repo.get_training_run(conn, training_run_id)
    assert training_service.read_train_log_summary(run) is None


@pytest.mark.parametrize("content", [None, "", TRAIN_LOG_HEADER + "\n"])
def test_read_train_log_summary_returns_none_when_there_is_nothing_to_read(
    conn, tmp_path, content
):
    training_run_id, _, output_dir = _train_run_with_log(conn, tmp_path, None)
    if content is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "train_log.csv").write_text(content)

    run = repo.get_training_run(conn, training_run_id)
    assert training_service.read_train_log_summary(run) is None


def test_finalize_dead_run_records_real_steps_even_with_no_lifecycle_event(conn, tmp_path):
    """The killed-run case, and the reason the CSV is read before the early return.

    A process killed outright prints no worker_finished line, so there is no
    telemetry to recover — but krea2.metrics flushes every row as it writes it, so
    the CSV survives intact. That is exactly the run whose real step count matters.
    """
    training_run_id, log_path, _ = _train_run_with_log(conn, tmp_path, range(4, 401, 4))
    log_path.write_text("free-text output, killed before it could finish\n")
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="failed")

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.status == "failed"
    assert updated.duration_seconds is None      # genuinely unknown
    assert updated.steps_executed == 400         # but this is not
    assert updated.metrics["updates_logged"] == 100


def test_finalize_dead_run_stores_metrics_alongside_the_lifecycle_telemetry(conn, tmp_path):
    training_run_id, log_path, _ = _train_run_with_log(conn, tmp_path, range(4, 1201, 4))
    log_path.write_text(
        '{"event": "worker_finished", "worker": "train", "duration_seconds": 600.0, '
        '"gpu_seconds": 600.0}\n'
    )
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="failed")

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.status == "completed"
    assert updated.duration_seconds == 600.0
    assert updated.steps_executed == 1200


CHECKPOINT_LOG_HEADER = (
    "step,epoch,reason,timestamp,elapsed_seconds,steps_delta,num_images,launch_id"
)


def _write_checkpoint_log(output_dir: Path, spans, launch="L1") -> None:
    """spans: (step, reason, elapsed, steps_delta) tuples."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [CHECKPOINT_LOG_HEADER] + [
        f"{step},1,{reason},1000.000,{elapsed:.3f},{delta},40,{launch}"
        for step, reason, elapsed, delta in spans
    ]
    (output_dir / "checkpoint_log.csv").write_text("\n".join(rows) + "\n")


def test_read_checkpoint_log_summary_reads_the_spans(conn, tmp_path):
    training_run_id, _, output_dir = _train_run_with_log(conn, tmp_path, [4, 8])
    _write_checkpoint_log(output_dir, [(100, "periodic", 120.0, 100),
                                       (137, "interrupt", 30.0, 37)])

    summary = training_service.read_checkpoint_log_summary(
        repo.get_training_run(conn, training_run_id)
    )

    assert summary.checkpoint_count == 2
    assert summary.interrupted_count == 1
    assert summary.total_elapsed_seconds == 150.0
    assert summary.median_seconds_per_image == 3.0   # 120s over 40 unique images


def test_read_checkpoint_log_summary_is_none_when_the_run_never_saved(conn, tmp_path):
    """The common case for every run launched before checkpoint logging existed."""
    training_run_id, _, _ = _train_run_with_log(conn, tmp_path, [4, 8])

    assert training_service.read_checkpoint_log_summary(
        repo.get_training_run(conn, training_run_id)
    ) is None


def test_finalize_dead_run_stores_the_checkpoint_spans_too(conn, tmp_path):
    training_run_id, log_path, output_dir = _train_run_with_log(
        conn, tmp_path, range(4, 401, 4)
    )
    _write_checkpoint_log(output_dir, [(100, "periodic", 120.0, 100),
                                       (200, "periodic", 110.0, 100)])
    log_path.write_text("killed before it could finish\n")
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="failed")

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.steps_executed == 400                        # train_log, unchanged
    assert updated.checkpoint_metrics["checkpoint_count"] == 2   # and the new blob
    assert updated.checkpoint_metrics["total_elapsed_seconds"] == 230.0


def test_a_resumed_trainings_launches_survive_into_the_stored_snapshot(conn, tmp_path):
    """Two processes, one output_dir, one record — with the launches still separable."""
    training_run_id, log_path, output_dir = _train_run_with_log(
        conn, tmp_path, range(4, 401, 4)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoint_log.csv").write_text(
        "\n".join([
            CHECKPOINT_LOG_HEADER,
            "100,1,periodic,1000.000,120.000,100,40,first",
            "200,2,interrupt,1120.000,110.000,100,40,first",
            "300,3,periodic,9000.000,130.000,100,40,second",   # after the resume
        ]) + "\n"
    )
    log_path.write_text("killed before it could finish\n")

    training_service.finalize_dead_run(
        conn, repo.get_training_run(conn, training_run_id), fallback_status="failed"
    )

    stored = repo.get_training_run(conn, training_run_id).checkpoint_metrics
    assert stored["launch_count"] == 2
    assert [i["launch_ordinal"] for i in stored["intervals"]] == [1, 1, 2]
    # The 10_000s the process spent dead is not in there: each launch times its own.
    assert stored["total_elapsed_seconds"] == 360.0


def _write_fake_checkpoint(path: Path, step: int, mtime: float, images: str = "21"):
    import json as _json
    import os
    import struct
    header = _json.dumps({"__metadata__": {
        "ss_num_train_images": images,
        "training_info": _json.dumps({"step": step, "epoch": 0}),
    }}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    os.utime(path, (mtime, mtime))


def test_a_run_with_no_log_is_reconstructed_from_its_checkpoint_files(conn, tmp_path):
    """Every training launched before the trainer logged its saves.

    Modelled on train-e2aae046: two launches, a stop at 1852, and 744s where the
    process was dead that must not be charged as training time.
    """
    output_dir = tmp_path / "checkpoints"
    output_dir.mkdir(parents=True)
    _write_fake_checkpoint(output_dir / "dh_step_1800.safetensors", 1800, 4_000.0)
    _write_fake_checkpoint(output_dir / "dh_step_1852.safetensors", 1852, 4_126.0)
    _write_fake_checkpoint(output_dir / "dh_step_2100.safetensors", 2100, 5_513.0)

    import dataclasses
    from datetime import datetime, timezone

    started = datetime(2026, 8, 3, 15, 46, tzinfo=timezone.utc)
    first = repo.TrainingRun(
        training_run_id="t1", dataset_run_id="r1", kind="train", status="stopped",
        pid=1, log_path=str(tmp_path / "a.txt"),
        config={"output_dir": str(output_dir), "save_every": 300},
        started_at=started, finished_at=None,
    )
    # The relaunch: 4_870.0 epoch seconds, i.e. after the stop and before step 2100.
    second = dataclasses.replace(
        first,
        training_run_id="t2",
        started_at=datetime.fromtimestamp(4_870.0, tz=timezone.utc),
    )

    summary = training_service.reconstruct_checkpoint_log_summary([first, second])

    assert summary.is_reconstructed is True
    assert summary.launch_count == 2
    assert [i.step for i in summary.intervals] == [1800, 1852, 2100]
    assert [i.reason for i in summary.intervals] == ["periodic", "interrupt", "periodic"]
    # 5513 - 4870, not 5513 - 4126: the 744s the process spent dead is not training.
    assert summary.intervals[2].elapsed_seconds == 643.0
    assert summary.intervals[2].steps_delta == 248
    assert summary.images_trained == 21


def test_reconstruction_needs_checkpoints_on_disk(conn, tmp_path):
    run = repo.TrainingRun(
        training_run_id="t1", dataset_run_id="r1", kind="train", status="completed",
        pid=1, log_path=str(tmp_path / "a.txt"),
        config={"output_dir": str(tmp_path / "reclaimed")},
        started_at=None, finished_at=None,
    )

    assert training_service.reconstruct_checkpoint_log_summary([run]) is None
    assert training_service.reconstruct_checkpoint_log_summary([]) is None


def test_finalize_dead_run_stores_nothing_when_neither_csv_exists(conn, tmp_path):
    training_run_id, log_path, _ = _train_run_with_log(conn, tmp_path, None)
    log_path.write_text("nothing structured here\n")
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="failed")

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.steps_executed is None
    assert updated.checkpoint_metrics == {}


def test_finalize_dead_run_on_a_precache_row_leaves_the_metrics_alone(conn, tmp_path):
    log_path = tmp_path / "log.txt"
    log_path.write_text("nothing structured here\n")
    training_run_id = repo.create_training_run(
        conn, dataset_run_id="r1", kind="precache", pid=1, log_path=str(log_path), config={}
    )
    run = repo.get_training_run(conn, training_run_id)

    training_service.finalize_dead_run(conn, run, fallback_status="failed")

    assert repo.get_training_run(conn, training_run_id).steps_executed is None


def test_stopping_a_run_records_how_far_it_got(conn, tmp_path, monkeypatch):
    # A stopped run leaves 'running' at once, so finalize_dead_run never revisits
    # it — whatever is written here is all it will ever have.
    monkeypatch.setattr(training_service.training_runner, "stop_process", lambda pid: True)
    training_run_id, _, _ = _train_run_with_log(conn, tmp_path, range(4, 401, 4))

    training_service.stop_training(conn, training_run_id)

    updated = repo.get_training_run(conn, training_run_id)
    assert updated.status == "stopped"
    assert updated.steps_executed == 400
    assert updated.duration_seconds is not None and updated.duration_seconds >= 0


def test_dataset_and_cache_dirs_are_scoped_under_the_runtime(fake_model_dir):
    dataset_dir = training_service.dataset_dir_for("my_concept")
    cache_dir = training_service.cache_dir_for("my_concept")

    assert dataset_dir == fake_model_dir / "datasets" / "my_concept"
    assert cache_dir == fake_model_dir / "cache" / "my_concept"


def _write_dataset(root: Path, name: str, captions: list[str]) -> Path:
    """A minimal training_runtime/datasets/{name}/ with one .txt per caption."""
    dataset_dir = root / "datasets" / name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for i, caption in enumerate(captions):
        (dataset_dir / f"img_{i}.txt").write_text(caption, encoding="utf-8")
    return dataset_dir


def test_detect_dataset_version_conflict_finds_a_stale_earlier_version(fake_model_dir):
    _write_dataset(fake_model_dir, "vu_bd_v1", ["vu_bd_v1, a photo"])
    _write_dataset(fake_model_dir, "vu_bd_v2", ["vu_bd_v1, a photo", "vu_bd_v1, another"])

    conflict = training_service.detect_dataset_version_conflict("vu_bd_v2")

    assert conflict is not None
    assert conflict.current_name == "vu_bd_v2"
    assert conflict.stale_trigger_word == "vu_bd_v1"
    assert conflict.affected_files == 2
    assert conflict.suggested_next_version == "vu_bd_v3"


def test_detect_dataset_version_conflict_suggests_v3_even_when_v4_already_exists(
    fake_model_dir,
):
    """The next suggestion must be the first free slot after the current version,
    not the global max + 1 — otherwise a pre-existing v4 (e.g. a WIP folder) would
    make the suggestion skip straight past the actually-free v3."""
    _write_dataset(fake_model_dir, "vu_bd_v1", ["vu_bd_v1, a photo"])
    _write_dataset(fake_model_dir, "vu_bd_v2", ["vu_bd_v1, a photo"])
    _write_dataset(fake_model_dir, "vu_bd_v4", ["vu_bd_v4, a photo"])

    conflict = training_service.detect_dataset_version_conflict("vu_bd_v2")

    assert conflict is not None
    assert conflict.suggested_next_version == "vu_bd_v3"


def test_detect_dataset_version_conflict_skips_a_taken_next_version(fake_model_dir):
    """If v3 is already claimed by another dataset, the suggestion must skip past
    it to the next actually-free slot instead of colliding with it."""
    _write_dataset(fake_model_dir, "vu_bd_v1", ["vu_bd_v1, a photo"])
    _write_dataset(fake_model_dir, "vu_bd_v2", ["vu_bd_v1, a photo"])
    _write_dataset(fake_model_dir, "vu_bd_v3", ["vu_bd_v3, a photo"])

    conflict = training_service.detect_dataset_version_conflict("vu_bd_v2")

    assert conflict is not None
    assert conflict.suggested_next_version == "vu_bd_v4"


def test_detect_dataset_version_conflict_is_none_when_captions_are_already_current(
    fake_model_dir,
):
    _write_dataset(fake_model_dir, "vu_bd_v1", ["vu_bd_v1, a photo"])
    _write_dataset(fake_model_dir, "vu_bd_v2", ["vu_bd_v2, a photo"])

    assert training_service.detect_dataset_version_conflict("vu_bd_v2") is None


def test_detect_dataset_version_conflict_is_none_without_a_versioned_name(fake_model_dir):
    _write_dataset(fake_model_dir, "my_concept", ["sks, a photo"])

    assert training_service.detect_dataset_version_conflict("my_concept") is None


def test_detect_dataset_version_conflict_is_none_without_sibling_versions(fake_model_dir):
    _write_dataset(fake_model_dir, "vu_bd_v1", ["vu_bd_v1, a photo"])

    assert training_service.detect_dataset_version_conflict("vu_bd_v1") is None


def test_detect_dataset_version_conflict_ignores_partial_word_matches(fake_model_dir):
    """vu_bd_v1 must not match inside vu_bd_v10 or vu_bd_v1_extra — whole-word only."""
    _write_dataset(fake_model_dir, "vu_bd_v1", ["vu_bd_v1, a photo"])
    _write_dataset(fake_model_dir, "vu_bd_v2", ["vu_bd_v1_extra, a photo, vu_bd_v10 style"])

    assert training_service.detect_dataset_version_conflict("vu_bd_v2") is None


def test_update_captions_in_dataset_dir_replaces_whole_words_only(tmp_path):
    dataset_dir = tmp_path / "vu_bd_v2"
    dataset_dir.mkdir()
    (dataset_dir / "a.txt").write_text("vu_bd_v1, a photo of a dog", encoding="utf-8")
    (dataset_dir / "b.txt").write_text("vu_bd_v1_extra style, unrelated", encoding="utf-8")
    (dataset_dir / "c.txt").write_text("no mention here", encoding="utf-8")

    updated = training_service.update_captions_in_dataset_dir(
        dataset_dir, "vu_bd_v1", "vu_bd_v2"
    )

    assert updated == 1
    assert (dataset_dir / "a.txt").read_text(encoding="utf-8") == "vu_bd_v2, a photo of a dog"
    assert (dataset_dir / "b.txt").read_text(
        encoding="utf-8"
    ) == "vu_bd_v1_extra style, unrelated"
    assert (dataset_dir / "c.txt").read_text(encoding="utf-8") == "no mention here"


def test_update_captions_in_dataset_dir_keeps_a_backup(tmp_path):
    dataset_dir = tmp_path / "vu_bd_v2"
    dataset_dir.mkdir()
    (dataset_dir / "a.txt").write_text("vu_bd_v1, a photo", encoding="utf-8")

    training_service.update_captions_in_dataset_dir(dataset_dir, "vu_bd_v1", "vu_bd_v2")

    assert (dataset_dir / "a.txt.bak").read_text(encoding="utf-8") == "vu_bd_v1, a photo"


def test_update_captions_in_dataset_dir_returns_zero_when_nothing_matches(tmp_path):
    dataset_dir = tmp_path / "vu_bd_v2"
    dataset_dir.mkdir()
    (dataset_dir / "a.txt").write_text("vu_bd_v2, already current", encoding="utf-8")

    updated = training_service.update_captions_in_dataset_dir(
        dataset_dir, "vu_bd_v1", "vu_bd_v2"
    )

    assert updated == 0


def _write_checkpoint(output_dir: Path, step: int) -> None:
    """The three files krea2.state.CheckpointManager.has_checkpoint() looks for."""
    (output_dir / "resume_checkpoint").mkdir(parents=True, exist_ok=True)
    (output_dir / "resume_checkpoint" / "adapter_model.safetensors").write_bytes(b"w")
    (output_dir / "optimizer.pt").write_bytes(b"o")
    (output_dir / "current_step.txt").write_text(str(step))


def _record_train_run(conn, output_dir: Path, *, total_steps: int = 1200, status: str = "stopped"):
    training_run_id = repo.create_training_run(
        conn,
        dataset_run_id="run-1",
        kind="train",
        pid=99999,
        log_path=str(output_dir.parent / "log.txt"),
        config={
            "model_id": "/m",
            "dataset_path": "/d",
            "cache_dir": "/c",
            "output_dir": str(output_dir),
            "trigger_word": "sks_test",
            "checkpoint_prefix": "my_concept",
            "total_steps": total_steps,
            "lr": 1e-4,
            "lora_rank": 16,
            "lora_alpha": 32,
            "batch_size": 1,
            "grad_accum_steps": 4,
            "save_every": 25,
            "seed": 42,
            "warmup_steps": 100,
            "lr_scheduler": "cosine",
            "lr_num_cycles": 3,
            "timestep_weighting": "none",
            "noise_offset": 0.0,
            "caption_dropout_rate": 0.0,
        },
    )
    repo.update_training_run_status(conn, training_run_id, status)
    return training_run_id


def test_checkpoint_step_reads_a_complete_checkpoint(tmp_path):
    _write_checkpoint(tmp_path, 850)

    assert training_service.checkpoint_step(tmp_path) == 850


@pytest.mark.parametrize(
    "missing", ["optimizer.pt", "current_step.txt", "resume_checkpoint/adapter_model.safetensors"]
)
def test_checkpoint_step_rejects_an_incomplete_checkpoint(tmp_path, missing):
    """Any one of the three files absent means the trainer would refuse it too —
    the hub must not offer a resume the trainer will silently start from 0."""
    _write_checkpoint(tmp_path, 850)
    (tmp_path / missing).unlink()

    assert training_service.checkpoint_step(tmp_path) is None


def test_find_resume_points_lists_only_runs_with_a_checkpoint(conn, tmp_path):
    with_ckpt = tmp_path / "train-a" / "checkpoints"
    _write_checkpoint(with_ckpt, 400)
    without_ckpt = tmp_path / "train-b" / "checkpoints"
    without_ckpt.mkdir(parents=True)
    _record_train_run(conn, with_ckpt)
    _record_train_run(conn, without_ckpt)

    points = training_service.find_resume_points(conn, "run-1")

    assert [(p.step, p.output_dir) for p in points] == [(400, with_ckpt)]
    assert points[0].total_steps == 1200


def test_find_resume_points_ignores_a_still_running_run(conn, tmp_path):
    output_dir = tmp_path / "train-a" / "checkpoints"
    _write_checkpoint(output_dir, 400)
    _record_train_run(conn, output_dir, status="running")

    assert training_service.find_resume_points(conn, "run-1") == []


def test_resume_training_reuses_the_original_output_dir_and_hyperparameters(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    """The resumed launch must point at the same output_dir — that is where the
    trainer finds the checkpoint and appends train_log.csv — while getting a log
    of its own so the original run's log is not truncated."""
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))
    output_dir = tmp_path / "train-a" / "checkpoints"
    _write_checkpoint(output_dir, 400)
    original_id = _record_train_run(conn, output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]

    resumed_id = training_service.resume_training(
        conn, dataset_run_id="run-1", resume_point=point, total_steps=2000
    )

    resumed = repo.get_training_run(conn, resumed_id)
    assert resumed_id != original_id
    assert resumed.config["output_dir"] == str(output_dir)
    assert resumed.config["total_steps"] == 2000
    assert resumed.config["lora_rank"] == 16  # carried over untouched
    assert resumed.config["checkpoint_prefix"] == "my_concept"  # carried over untouched
    assert resumed.log_path != repo.get_training_run(conn, original_id).log_path

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(resumed.pid, grace_period_seconds=1)


def test_resume_training_refuses_a_total_below_the_checkpoint(conn, tmp_path):
    """The trainer would just report 'nothing to do' and exit — catch it here
    instead of burning a pre-cache and a launch to find out."""
    output_dir = tmp_path / "train-a" / "checkpoints"
    _write_checkpoint(output_dir, 1200)
    _record_train_run(conn, output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]

    with pytest.raises(training_service.ResumeUnavailable, match="step 1200"):
        training_service.resume_training(
            conn, dataset_run_id="run-1", resume_point=point, total_steps=1200
        )


# ── fork_training ────────────────────────────────────────────────────────────

def _branch(label: str = "variant", dataset_name: str = "my_concept__variant"):
    return training_service.BranchSpec(
        label=label, dataset_name=dataset_name, trigger_word="sks_test",
        dataset_content_hash="hash-a", weight_profile={"priority": 1.5, "good": 1.0, "bad": 0.5},
    )


def test_run_id_can_never_be_set_on_a_train_launch():
    """krea2.state.restore() discards any checkpoint whose run_id.txt does not match
    cfg.run_id — and TrainSettings has no run_id field, which is the only reason
    forking (and resuming) a checkpoint is safe at all. Adding the field back would
    make every fork silently restart at step 0. See krea2/state.py:96."""
    from feature_pipeline.domain.worker_contracts import TrainSettings

    assert "run_id" not in TrainSettings.model_fields


def test_fork_training_uses_a_fresh_output_dir_and_leaves_the_parent_intact(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))
    parent_output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(parent_output_dir, 1500)
    _record_train_run(conn, parent_output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]

    branch_id = training_service.fork_training(
        conn, dataset_run_id="run-1", fork_point=point, branch=_branch(),
        total_steps=3000,
    )

    branch = repo.get_training_run(conn, branch_id)
    assert Path(branch.config["output_dir"]) != parent_output_dir
    # The parent's checkpoint files still exist — a fork copies, it never moves.
    assert (parent_output_dir / "optimizer.pt").is_file()
    assert (parent_output_dir / "resume_checkpoint" / "adapter_model.safetensors").is_file()
    assert (parent_output_dir / "current_step.txt").read_text().strip() == "1500"
    # And the branch's own copy is there too.
    assert (Path(branch.config["output_dir"]) / "optimizer.pt").is_file()

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(branch.pid, grace_period_seconds=1)


def test_two_sibling_forks_share_lineage_but_get_different_output_dirs(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))
    parent_output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(parent_output_dir, 1500)
    parent_id = _record_train_run(conn, parent_output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]

    first_id = training_service.fork_training(
        conn, dataset_run_id="run-1", fork_point=point,
        branch=_branch("control", "my_concept__control"), total_steps=3000,
    )
    second_id = training_service.fork_training(
        conn, dataset_run_id="run-1", fork_point=point,
        branch=_branch("variant", "my_concept__variant"), total_steps=3000,
    )

    first = repo.get_training_run(conn, first_id)
    second = repo.get_training_run(conn, second_id)
    assert first.config["output_dir"] != second.config["output_dir"]
    assert first.fork_parent_run_id == parent_id
    assert second.fork_parent_run_id == parent_id
    assert first.fork_step == second.fork_step == 1500

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(first.pid, grace_period_seconds=1)
    training_runner.stop_process(second.pid, grace_period_seconds=1)


def test_fork_training_pins_hyperparameters_to_the_parent(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))
    parent_output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(parent_output_dir, 1500)
    _record_train_run(conn, parent_output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]

    branch_id = training_service.fork_training(
        conn, dataset_run_id="run-1", fork_point=point, branch=_branch(),
        total_steps=3000, save_every=50,
    )

    config = repo.get_training_run(conn, branch_id).config
    assert config["lr"] == point.config["lr"]
    assert config["lora_rank"] == point.config["lora_rank"]
    assert config["lora_alpha"] == point.config["lora_alpha"]
    assert config["seed"] == point.config["seed"]
    assert config["batch_size"] == point.config["batch_size"]
    assert config["grad_accum_steps"] == point.config["grad_accum_steps"]
    assert config["lr_scheduler"] == point.config["lr_scheduler"]
    assert config["warmup_steps"] == point.config["warmup_steps"]
    # The only two knobs a fork is allowed to change.
    assert config["total_steps"] == 3000
    assert config["save_every"] == 50

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(repo.get_training_run(conn, branch_id).pid, grace_period_seconds=1)


def test_fork_training_points_the_branch_at_its_own_dataset_and_cache(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))
    parent_output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(parent_output_dir, 1500)
    _record_train_run(conn, parent_output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]

    branch_id = training_service.fork_training(
        conn, dataset_run_id="run-1", fork_point=point,
        branch=_branch("variant", "my_concept__variant"), total_steps=3000,
    )

    config = repo.get_training_run(conn, branch_id).config
    assert config["dataset_path"] == str(training_service.dataset_dir_for("my_concept__variant"))
    assert config["cache_dir"] == str(training_service.cache_dir_for("my_concept__variant"))
    assert config["dataset_path"] != point.config["dataset_path"]

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(repo.get_training_run(conn, branch_id).pid, grace_period_seconds=1)


def test_fork_training_refuses_a_total_at_or_below_the_checkpoint(conn, tmp_path):
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 1500)
    _record_train_run(conn, output_dir, total_steps=1500)
    point = training_service.find_resume_points(conn, "run-1")[0]

    with pytest.raises(training_service.ForkUnavailable, match="step 1500"):
        training_service.fork_training(
            conn, dataset_run_id="run-1", fork_point=point, branch=_branch(),
            total_steps=1500,
        )


def test_fork_training_refuses_a_missing_checkpoint(conn, tmp_path):
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 1500)
    _record_train_run(conn, output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]
    # The parent's checkpoint gets reclaimed after the resume point was read.
    (output_dir / "optimizer.pt").unlink()

    with pytest.raises(training_service.ForkUnavailable):
        training_service.fork_training(
            conn, dataset_run_id="run-1", fork_point=point, branch=_branch(),
            total_steps=3000,
        )


def test_fork_training_refuses_reusing_the_parents_dataset_folder(conn, tmp_path):
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 1500)
    _record_train_run(conn, output_dir)
    point = training_service.find_resume_points(conn, "run-1")[0]
    parent_dataset_name = Path(point.config["dataset_path"]).name

    with pytest.raises(training_service.ForkUnavailable):
        training_service.fork_training(
            conn, dataset_run_id="run-1", fork_point=point,
            branch=training_service.BranchSpec(
                label="variant", dataset_name=parent_dataset_name, trigger_word="sks_test",
            ),
            total_steps=3000,
        )


# ── warm fork points ────────────────────────────────────────────────────────
#
# krea2.state rewrites resume_checkpoint/ and optimizer.pt in place on every save, so a
# finished run has exactly one restorable state — its last. Steps 300, 600, 900… survive
# only as per-step exports, which carry weights and nothing else. These pin that those
# show up as forkable, that the restorable one still wins where both exist, and that a
# branch started from an export is staged as a warm start rather than a copy.


def _write_step_export(output_dir: Path, step: int, *, final: bool = False) -> Path:
    """A per-step export: `transformer.*` keys over a blob, the way export_lora writes."""
    import json
    import struct

    name = "my_concept_FINAL" if final else f"my_concept_step_{step}"
    path = output_dir / f"{name}.safetensors"
    header = {
        "__metadata__": {"training_info": json.dumps({"step": step, "epoch": 0})},
        "transformer.img_in.lora_A.default.weight": {
            "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8],
        },
    }
    encoded = json.dumps(header).encode("utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(8))
    return path


def test_find_fork_points_offers_the_per_step_exports_below_the_checkpoint(conn, tmp_path):
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    for step in (300, 600, 900):
        _write_step_export(output_dir, step)
    _record_train_run(conn, output_dir)

    points = training_service.find_fork_points(conn, dataset_run_id="run-1")

    assert [(p.step, p.kind) for p in points] == [
        (900, "exact"), (600, "warm"), (300, "warm")
    ]


def test_find_fork_points_never_offers_a_warm_duplicate_of_the_checkpoint(conn, tmp_path):
    """Step 900 exists both ways here; the restorable one is strictly better."""
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    _write_step_export(output_dir, 900)
    _record_train_run(conn, output_dir)

    points = training_service.find_fork_points(conn, dataset_run_id="run-1")

    assert [p.kind for p in points if p.step == 900] == ["exact"]


def test_find_fork_points_skips_the_final_export(conn, tmp_path):
    """It duplicates the last per-step file — two entries would offer one state twice."""
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    _write_step_export(output_dir, 600)
    _write_step_export(output_dir, 600, final=True)
    _record_train_run(conn, output_dir)

    warm = [p for p in training_service.find_fork_points(conn, dataset_run_id="run-1")
            if p.kind == "warm"]

    assert [p.step for p in warm] == [600]


def test_a_resumed_lineage_offers_its_checkpoint_once_not_once_per_launch(conn, tmp_path):
    """A resume reuses its parent's output_dir, so N launches share one checkpoint.
    Offering it N times is N identical choices leading to the identical relaunch — and
    with warm points each duplicate drags every per-step export along with it."""
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    _write_step_export(output_dir, 300)
    _record_train_run(conn, output_dir)
    _record_train_run(conn, output_dir)  # the resume: same output_dir, new row
    _record_train_run(conn, output_dir)

    points = training_service.find_fork_points(conn, dataset_run_id="run-1")

    assert [(p.step, p.kind) for p in points] == [(900, "exact"), (300, "warm")]


def test_the_kept_launch_of_a_resumed_lineage_is_the_newest(conn, tmp_path):
    """Its config carries whatever total_steps was last raised to; an older row's would
    send the branch back to a target the lineage has already passed."""
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    _record_train_run(conn, output_dir, total_steps=1200)
    _record_train_run(conn, output_dir, total_steps=4000)

    points = training_service.find_resume_points(conn, "run-1")

    assert [p.total_steps for p in points] == [4000]


def test_distinct_lineages_are_all_offered(conn, tmp_path):
    """Deduplication is per output_dir, not per dataset — two separate trainings of one
    dataset are two genuinely different starting points."""
    first = tmp_path / "train-a" / "checkpoints"
    second = tmp_path / "train-b" / "checkpoints"
    _write_checkpoint(first, 900)
    _write_checkpoint(second, 600)
    _record_train_run(conn, first)
    _record_train_run(conn, second)

    points = training_service.find_resume_points(conn, "run-1")

    assert sorted(p.output_dir for p in points) == sorted([first, second])


def test_find_resume_points_still_returns_only_restorable_state(conn, tmp_path):
    """The UI filters on `kind` to decide what resume may offer; if find_resume_points
    ever started returning warm points, resume would silently start losing optimizers."""
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    _write_step_export(output_dir, 300)
    _record_train_run(conn, output_dir)

    points = training_service.find_resume_points(conn, "run-1")

    assert [(p.step, p.kind) for p in points] == [(900, "exact")]


def test_forking_a_warm_point_stages_weights_without_an_optimizer(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT", _write_stub(tmp_path, STUB_TRAIN))
    parent_output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(parent_output_dir, 900)
    _write_step_export(parent_output_dir, 300)
    parent_id = _record_train_run(conn, parent_output_dir)
    warm = [p for p in training_service.find_fork_points(conn, dataset_run_id="run-1")
            if p.kind == "warm"][0]

    branch_id = training_service.fork_training(
        conn, dataset_run_id="run-1", fork_point=warm, branch=_branch(), total_steps=3000,
    )

    branch = repo.get_training_run(conn, branch_id)
    branch_output_dir = Path(branch.config["output_dir"])
    assert (branch_output_dir / "resume_checkpoint" / "adapter_model.safetensors").is_file()
    assert (branch_output_dir / "warm_start.json").is_file()
    # No restorable state was invented — the trainer must take the warm path, and the
    # hub's own checkpoint_step must keep saying there is nothing to resume here.
    assert not (branch_output_dir / "optimizer.pt").exists()
    assert training_service.checkpoint_step(branch_output_dir) is None
    assert branch.fork_step == 300
    assert branch.fork_parent_run_id == parent_id

    from feature_pipeline.infrastructure import training_runner

    training_runner.stop_process(branch.pid, grace_period_seconds=1)


def test_forking_a_warm_point_refuses_a_total_at_or_below_that_step(conn, tmp_path):
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    _write_step_export(output_dir, 300)
    _record_train_run(conn, output_dir)
    warm = [p for p in training_service.find_fork_points(conn, dataset_run_id="run-1")
            if p.kind == "warm"][0]

    with pytest.raises(training_service.ForkUnavailable, match="step 300"):
        training_service.fork_training(
            conn, dataset_run_id="run-1", fork_point=warm, branch=_branch(), total_steps=300,
        )


def test_forking_a_warm_point_whose_export_vanished_is_refused(conn, tmp_path):
    """The exports rotate (max_checkpoints_to_keep), so the one an operator picked can
    be gone by the time they press the button."""
    output_dir = tmp_path / "train-parent" / "checkpoints"
    _write_checkpoint(output_dir, 900)
    export = _write_step_export(output_dir, 300)
    _record_train_run(conn, output_dir)
    warm = [p for p in training_service.find_fork_points(conn, dataset_run_id="run-1")
            if p.kind == "warm"][0]
    export.unlink()

    with pytest.raises(training_service.ForkUnavailable, match="gone"):
        training_service.fork_training(
            conn, dataset_run_id="run-1", fork_point=warm, branch=_branch(), total_steps=3000,
        )


def test_training_log_csv_path_follows_the_recorded_output_dir():
    """A resumed run's output_dir is the original run's, not a sibling of its log."""
    run = repo.TrainingRun(
        training_run_id="t2",
        dataset_run_id="r1",
        kind="train",
        status="running",
        pid=1,
        log_path="/x/runs/train-resumed/log.txt",
        config={"output_dir": "/x/runs/train-original/checkpoints"},
        started_at=None,
        finished_at=None,
    )

    assert training_service.training_log_csv_path(run) == Path(
        "/x/runs/train-original/checkpoints/train_log.csv"
    )


def test_training_log_csv_path_is_next_to_the_checkpoints():
    run = repo.TrainingRun(
        training_run_id="t1",
        dataset_run_id="r1",
        kind="train",
        status="running",
        pid=1,
        log_path="/x/runs/train-abc/log.txt",
        config={},
        started_at=None,
        finished_at=None,
    )

    assert training_service.training_log_csv_path(run) == Path(
        "/x/runs/train-abc/checkpoints/train_log.csv"
    )


def test_checkpoint_log_csv_path_follows_the_same_output_dir():
    """It is a sibling of train_log.csv, so a resume must resolve it the same way."""
    run = repo.TrainingRun(
        training_run_id="t2",
        dataset_run_id="r1",
        kind="train",
        status="running",
        pid=1,
        log_path="/x/runs/train-resumed/log.txt",
        config={"output_dir": "/x/runs/train-original/checkpoints"},
        started_at=None,
        finished_at=None,
    )

    assert training_service.checkpoint_log_csv_path(run) == Path(
        "/x/runs/train-original/checkpoints/checkpoint_log.csv"
    )


def test_checkpoint_log_csv_path_is_next_to_the_checkpoints():
    run = repo.TrainingRun(
        training_run_id="t1",
        dataset_run_id="r1",
        kind="train",
        status="running",
        pid=1,
        log_path="/x/runs/train-abc/log.txt",
        config={},
        started_at=None,
        finished_at=None,
    )

    assert training_service.checkpoint_log_csv_path(run) == Path(
        "/x/runs/train-abc/checkpoints/checkpoint_log.csv"
    )


def test_start_training_ltx23_launches_ltx23_workers(conn, fake_model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT_LTX23", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(
        training_service, "TRAIN_SCRIPT_LTX23", _write_stub(tmp_path, STUB_TRAIN)
    )

    training_run_id = training_service.start_training(
        conn,
        dataset_run_id="run-ltx-1",
        dataset_name="video_concept",
        trigger_word="sks_test",
        config=training_service.LTX23TrainingConfig(total_steps=50, lora_rank=32),
        target_model="ltx23",
    )

    train_run = repo.get_training_run(conn, training_run_id)
    assert train_run.kind == "train"
    assert train_run.status == "running"
    assert train_run.config["total_steps"] == 50
    assert train_run.config["lora_rank"] == 32
    assert train_run.config["lora_key_prefix"] == "diffusion_model."

    from feature_pipeline.infrastructure import training_runner
    training_runner.stop_process(train_run.pid, grace_period_seconds=1)


def test_ltx23_resolution_reaches_the_precache_and_stays_out_of_the_train_settings(
    conn, fake_model_dir, tmp_path, monkeypatch
):
    """The LTX pre-cache used to get the worker's 512^2 default whatever the UI chose."""
    monkeypatch.setattr(
        training_service, "PRECACHE_SCRIPT_LTX23", _write_stub(tmp_path, SUCCESSFUL_PRECACHE)
    )
    monkeypatch.setattr(training_service, "TRAIN_SCRIPT_LTX23", _write_stub(tmp_path, STUB_TRAIN))

    training_run_id = training_service.start_training(
        conn,
        dataset_run_id="run-ltx-res",
        dataset_name="video_concept",
        trigger_word="sks_test",
        config=training_service.LTX23TrainingConfig(total_steps=50, target_area=1024 * 1024),
        target_model="ltx23",
    )

    runs = repo.list_training_runs(conn, dataset_run_id="run-ltx-res")
    precache_run = next(r for r in runs if r.kind == "precache")
    assert precache_run.config["target_area"] == 1024 * 1024
    train_run = repo.get_training_run(conn, training_run_id)
    assert "target_area" not in train_run.config

    from feature_pipeline.infrastructure import training_runner
    training_runner.stop_process(train_run.pid, grace_period_seconds=1)


def test_cache_and_model_dir_resolution_for_ltx23(fake_model_dir, tmp_path, monkeypatch):
    cache_path = training_service.cache_dir_for("test_ds", target_model="ltx23")
    assert "cached_data_ltx23" in str(cache_path)

    krea_cache = training_service.cache_dir_for("test_ds", target_model="krea2")
    assert "cache" in str(krea_cache) and "cached_data_ltx23" not in str(krea_cache)



def test_model_arch_is_read_from_the_settings_keys() -> None:
    assert training_service.model_arch_of({"lora_key_prefix": "diffusion_model.", "lr": 1e-4}) == "ltx23"
    assert training_service.model_arch_of({"max_text_tokens": 384}) == "ltx23"
    assert training_service.model_arch_of({"lr": 1e-4, "lora_target": "attn+ff"}) == "krea2"


def test_blueprint_merge_validates_against_the_active_models_config():
    # LTX 2.3's own default is not a legal Krea 2 value, so validating its blueprint
    # against the Krea 2 class used to reject an untouched config.
    ltx_defaults = training_service.LTX23TrainingConfig().model_dump()
    assert ltx_defaults["timestep_sampling"] == "shifted_logit_normal"
    assert ltx_defaults["lora_only_attn"] is False

    merged, extra = training_service.merge_training_config_overrides(
        ltx_defaults, {"lr": 5e-5}, "ltx23"
    )

    assert merged["lr"] == 5e-5
    assert merged["timestep_sampling"] == "shifted_logit_normal"
    assert extra == []

    with pytest.raises(ValidationError):
        training_service.merge_training_config_overrides(ltx_defaults, {"lr": 5e-5})


def test_blueprint_merge_reports_keys_the_active_model_does_not_know():
    krea_defaults = training_service.TrainingConfig().model_dump()

    _, extra = training_service.merge_training_config_overrides(
        krea_defaults, {"lr": 5e-5, "conditioning_mode": "i2v"}
    )

    assert extra == ["conditioning_mode"]

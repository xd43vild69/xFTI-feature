import io
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from feature_pipeline.infrastructure.remote_output import SealedOutput, receive_output
from feature_pipeline.infrastructure.remote_package import PackageError, package_dataset
from feature_pipeline.pod.entrypoint import (
    EXIT_BAD_INPUT,
    BadInput,
    Envelope,
    PodPaths,
    WorkerResult,
    read_envelope,
    run_job,
)
from tests.fake_images import png_bytes

IDENTITY = "# public key: age1x\nAGE-SECRET-KEY-1TOPSECRETIDENTITY\n"
TOKEN = "hf_TOPSECRETTOKEN0000000000"


@contextmanager
def plain_encrypt(recipient, out_path):
    with out_path.open("wb") as f:
        yield f


@contextmanager
def plain_decrypt(identity_path, archive):
    with archive.open("rb") as f:
        yield f


def _setup(tmp_path: Path, digest=None):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.png").write_bytes(png_bytes())
    (src / "a.txt").write_text("caption")
    paths = PodPaths(tmp_path / "work", tmp_path / "shm")
    (paths.workdir / "in").mkdir(parents=True)
    pkg = package_dataset(src, [], "age1x", paths.archive, encryptor=plain_encrypt)
    job = {
        "run_name": "t-001", "recipient": "age1user", "dataset_digest": digest or pkg.manifest_digest,
        "max_runtime_hours": 4, "hf_repos": {"base": "org/base", "nf4": "org/nf4"},
        "precache": {"target_area": 1048576}, "train": {"total_steps": 50, "lr": 1e-4},
    }
    return Envelope(IDENTITY, TOKEN, job), paths


class Recorder:
    def __init__(self, results=None, write_weights=True):
        self.downloads = []
        self.runs = []
        self.results = results or {}
        self.write_weights = write_weights

    def download(self, item, dest, token):
        self.downloads.append((item, token))

    def run(self, script, settings, env_name, run_dir, log_path, seconds_left):
        name = script.name
        self.runs.append((name, settings, env_name, seconds_left))
        out = Path(settings.get("output_dir", log_path.parent))
        log_path.write_text(f"{name} log")
        if name.startswith("train") and self.write_weights:
            (out / "lora_step_50.safetensors").write_bytes(b"WEIGHTS")
            (out / "train_log.csv").write_text("step,loss\n")
        return self.results.get(name, WorkerResult(0))


def _go(env, paths, rec, **kw):
    return run_job(env, paths, Path("/opt/workers"), downloader=rec.download, runner=rec.run,
                   encryptor=plain_encrypt, decryptor=plain_decrypt, **kw)


def test_happy_path_stages_downloads_and_hands_back_a_verified_result(tmp_path):
    env, paths = _setup(tmp_path)
    rec = Recorder()
    assert _go(env, paths, rec) == 0

    assert [(d.repo, d.allow) for d, _ in rec.downloads] == [
        ("org/base", None), ("org/nf4", ["index.json"]),
        ("org/base", ["transformer/*"]), ("org/nf4", ["weights/*", "index.json"]),
    ]
    assert "transformer/*" in rec.downloads[0][0].ignore
    assert [r[0] for r in rec.runs] == ["precache_ltx23_worker.py", "train_ltx23_worker.py"]
    assert [r[2] for r in rec.runs] == ["PRECACHE_SETTINGS_PATH", "TRAIN_SETTINGS_PATH"]
    train = rec.runs[1][1]
    assert train["model_id"] == str(paths.model) and train["output_dir"] == str(paths.out)
    assert train["total_steps"] == 50

    # Sealed result opens locally and holds only weights and logs.
    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    got = receive_output(paths.sealed / "result.age", report, tmp_path / "id", tmp_path / "local", decryptor=plain_decrypt)
    assert "lora_step_50.safetensors" in got.files and "train.log" in got.files


def test_secrets_reach_only_the_downloader_and_are_wiped(tmp_path, capsys):
    env, paths = _setup(tmp_path)
    rec = Recorder()
    _go(env, paths, rec)
    assert all(tok == TOKEN for _, tok in rec.downloads)
    for _, settings, _, _ in rec.runs:
        assert TOKEN not in json.dumps(settings) and "SECRET" not in json.dumps(settings)
    out = capsys.readouterr().out
    assert "TOPSECRET" not in out and "a.png" not in out and "caption" not in out
    assert not paths.identity.exists() and not paths.dataset.exists() and not paths.cache.exists()
    assert "TOPSECRET" not in (paths.workdir / "status.json").read_text()


def test_wrong_dataset_stops_before_any_download(tmp_path):
    env, paths = _setup(tmp_path, digest="0" * 64)
    rec = Recorder()
    assert _go(env, paths, rec) == 1
    assert rec.downloads == [] and rec.runs == []
    assert not paths.identity.exists() and not paths.dataset.exists()


def test_precache_failure_skips_training_but_returns_the_logs(tmp_path):
    env, paths = _setup(tmp_path)
    rec = Recorder({"precache_ltx23_worker.py": WorkerResult(1)})
    assert _go(env, paths, rec) == 1
    assert [r[0] for r in rec.runs] == ["precache_ltx23_worker.py"]
    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    got = receive_output(paths.sealed / "result.age", report, tmp_path / "id", tmp_path / "local", decryptor=plain_decrypt)
    assert set(got.files) == {"precache.log"}


def test_deadline_in_training_exits_3_and_returns_only_the_latest_checkpoint(tmp_path):
    env, paths = _setup(tmp_path)
    paths.out.mkdir(parents=True, exist_ok=True)
    (paths.out / "lora_step_10.safetensors").write_bytes(b"OLD")
    os.utime(paths.out / "lora_step_10.safetensors", (1, 1))
    rec = Recorder({"train_ltx23_worker.py": WorkerResult(130, timed_out=True)})
    assert _go(env, paths, rec) == 3
    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    got = receive_output(paths.sealed / "result.age", report, tmp_path / "id", tmp_path / "local", decryptor=plain_decrypt)
    assert [n for n in got.files if n.endswith(".safetensors")] == ["lora_step_50.safetensors"]


def test_workers_get_the_time_that_is_left(tmp_path):
    env, paths = _setup(tmp_path)
    now = [0.0]
    rec = Recorder()

    def run(script, settings, env_name, run_dir, log_path, seconds_left):
        now[0] += 3600  # each phase takes an hour
        return rec.run(script, settings, env_name, run_dir, log_path, seconds_left)

    run_job(env, paths, Path("/w"), downloader=rec.download, runner=run, clock=lambda: now[0],
            encryptor=plain_encrypt, decryptor=plain_decrypt)
    assert [r[3] for r in rec.runs] == [4 * 3600, 3 * 3600]


def test_an_unexpected_crash_still_wipes_everything(tmp_path):
    env, paths = _setup(tmp_path)

    def boom(*a):
        raise RuntimeError("worker launcher broke")

    code = run_job(env, paths, Path("/w"), downloader=Recorder().download, runner=boom,
                   encryptor=plain_encrypt, decryptor=plain_decrypt)
    assert code == 1
    assert not paths.identity.exists() and not paths.dataset.exists()


def test_envelope_validation_never_echoes_secrets():
    good = {"identity": IDENTITY, "hf_token": TOKEN, "job": {
        "run_name": "r", "recipient": "age1u", "dataset_digest": "d", "max_runtime_hours": 1,
        "hf_repos": {}, "precache": {}, "train": {}}}
    assert read_envelope(io.StringIO(json.dumps(good) + "\n")).hf_token == TOKEN
    for bad in ("", "not json", json.dumps({**good, "identity": "TOPSECRET-not-a-key"}),
                json.dumps({**good, "job": {"run_name": "r"}})):
        with pytest.raises(BadInput) as e:
            read_envelope(io.StringIO(bad))
        assert "TOPSECRET" not in str(e.value) and TOKEN not in str(e.value)
    assert EXIT_BAD_INPUT == 2


def test_slow_network_exits_4_before_any_download_and_still_wipes(tmp_path, capsys):
    from feature_pipeline.pod.network_probe import ProbeReport

    env, paths = _setup(tmp_path)
    env.job["min_download_mbps"] = 200
    rec = Recorder()
    slow = lambda *a: ProbeReport(40.0, 10**11, 20000.0, False, False, "40 Mbps is below the minimum of 200")  # noqa: E731
    code = run_job(env, paths, Path("/w"), downloader=rec.download, runner=rec.run,
                   encryptor=plain_encrypt, decryptor=plain_decrypt, prober=slow)
    assert code == 4 and rec.downloads == [] and rec.runs == []
    out = capsys.readouterr().out
    assert "slow_network" in out and TOKEN not in out
    assert not paths.identity.exists() and not paths.dataset.exists()


def test_fast_network_continues_and_probes_the_whole_plan(tmp_path):
    from feature_pipeline.pod.network_probe import ProbeReport

    env, paths = _setup(tmp_path)
    env.job["min_download_mbps"] = 200
    seen = {}

    def prober(downloads, token, min_mbps, fraction, left):
        seen.update(n=len(downloads), token=token, min=min_mbps, fraction=fraction, left=left)
        return ProbeReport(900.0, 10**11, 900.0, False, True)

    rec = Recorder()
    code = run_job(env, paths, Path("/w"), downloader=rec.download, runner=rec.run,
                   encryptor=plain_encrypt, decryptor=plain_decrypt, prober=prober, clock=lambda: 0.0)
    assert code == 0 and len(rec.downloads) == 4
    assert seen == {"n": 4, "token": TOKEN, "min": 200.0, "fraction": 0.5, "left": 4 * 3600.0}


def test_without_a_minimum_the_probe_is_skipped(tmp_path):
    env, paths = _setup(tmp_path)

    def boom(*a):
        raise AssertionError("must not probe")

    rec = Recorder()
    assert run_job(env, paths, Path("/w"), downloader=rec.download, runner=rec.run,
                   encryptor=plain_encrypt, decryptor=plain_decrypt, prober=boom) == 0


def test_environment_that_cannot_run_the_job_exits_5_before_decrypting(tmp_path, capsys):
    env, paths = _setup(tmp_path)
    env.job["check_env"] = True
    bad = {"torch": "2.14.1+cu126", "torch_cuda": "12.6", "cuda_available": True, "capability": "120",
           "arch_list": ["sm_90"], "bnb_nf4": "ok", "shm_free_gb": 5.0}
    rec = Recorder()
    code = run_job(env, paths, Path("/w"), downloader=rec.download, runner=rec.run,
                   encryptor=plain_encrypt, decryptor=plain_decrypt, env_gatherer=lambda p: bad)
    assert code == 5 and rec.downloads == [] and not paths.dataset.exists()
    out = capsys.readouterr().out
    assert '"event": "env"' in out and "sm_120" in out and TOKEN not in out


def test_a_good_environment_is_reported_and_the_job_continues(tmp_path, capsys):
    env, paths = _setup(tmp_path)
    env.job["check_env"] = True
    good = {"torch": "2.8.0", "cuda_available": True, "capability": "120", "arch_list": ["sm_120"],
            "bnb_nf4": "ok", "shm_free_gb": 5.0, "ram_gb": 128.0}
    rec = Recorder()
    code = run_job(env, paths, Path("/w"), downloader=rec.download, runner=rec.run,
                   encryptor=plain_encrypt, decryptor=plain_decrypt, env_gatherer=lambda p: good)
    assert code == 0
    assert '"problems": []' in capsys.readouterr().out


def test_without_check_env_the_environment_is_not_probed(tmp_path):
    env, paths = _setup(tmp_path)

    def boom(p):
        raise AssertionError("must not probe")

    rec = Recorder()
    assert run_job(env, paths, Path("/w"), downloader=rec.download, runner=rec.run,
                   encryptor=plain_encrypt, decryptor=plain_decrypt, env_gatherer=boom) == 0


def test_stop_after_precache_never_fetches_the_transformer_or_trains(tmp_path, capsys):
    env, paths = _setup(tmp_path)
    env.job["stop_after"] = "precache"
    rec = Recorder()
    assert _go(env, paths, rec) == 0

    assert [(d.repo, d.allow) for d, _ in rec.downloads] == [("org/base", None), ("org/nf4", ["index.json"])]
    assert [r[0] for r in rec.runs] == ["precache_ltx23_worker.py"]
    assert '"event": "stopped"' in capsys.readouterr().out


def test_stop_after_precache_still_seals_the_logs_and_wipes_everything(tmp_path):
    env, paths = _setup(tmp_path)
    env.job["stop_after"] = "precache"
    assert _go(env, paths, Recorder()) == 0

    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    got = receive_output(paths.sealed / "result.age", report, tmp_path / "id", tmp_path / "local", decryptor=plain_decrypt)
    assert "precache.log" in got.files and not any(n.endswith(".safetensors") for n in got.files)
    assert not paths.identity.exists() and not paths.dataset.exists() and not paths.cache.exists()


def test_the_network_probe_only_counts_what_a_stopped_run_will_download(tmp_path):
    env, paths = _setup(tmp_path)
    env.job.update(stop_after="precache", min_download_mbps=1.0)
    seen = []

    def prober(items, token, min_mbps, fraction, seconds_left):
        from feature_pipeline.pod.network_probe import ProbeReport

        seen.append(list(items))
        return ProbeReport(500.0, 10**9, 10.0, False, True)

    _go(env, paths, Recorder(), prober=prober)
    assert len(seen[0]) == 2  # the precache stage only, not the transformer or the NF4 weights


def test_a_run_without_stop_after_trains_as_before(tmp_path):
    env, paths = _setup(tmp_path)
    rec = Recorder()
    assert _go(env, paths, rec) == 0 and len(rec.runs) == 2


def test_the_identity_is_wiped_even_when_sealing_blows_up_unexpectedly(tmp_path):
    import tarfile

    env, paths = _setup(tmp_path)

    @contextmanager
    def exploding_encryptor(recipient, out_path):
        raise tarfile.TarError("not an OSError or a PackageError")
        yield  # pragma: no cover

    rec = Recorder()
    with pytest.raises(tarfile.TarError):
        run_job(env, paths, Path("/opt/workers"), downloader=rec.download, runner=rec.run,
                encryptor=exploding_encryptor, decryptor=plain_decrypt)
    assert not paths.identity.exists() and not paths.dataset.exists() and not paths.cache.exists()


class _Boom(Recorder):
    """A download that dies with something that is not an OSError, as a network library may."""

    def download(self, item, dest, token):
        raise RuntimeError(f"connection failed for token {token} and key AGE-SECRET-KEY-1TOPSECRETIDENTITY")


def test_an_unexpected_download_error_is_reported_and_its_traceback_comes_back_sealed(tmp_path, capsys):
    env, paths = _setup(tmp_path)
    assert _go(env, paths, _Boom()) == 1
    stdout = capsys.readouterr().out
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    failed = next(e for e in events if e["event"] == "failed")
    assert failed["reason"] == "RuntimeError" and failed["phase"] == "download-precache"
    assert any(e["event"] == "sealed" for e in events) and not any(e["event"] == "seal_failed" for e in events)

    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    got = receive_output(paths.sealed / "result.age", report, tmp_path / "id", tmp_path / "local", decryptor=plain_decrypt)
    assert "entrypoint.log" in got.files
    log = (got.directory / "entrypoint.log").read_text()
    assert "RuntimeError" in log and "connection failed" in log
    assert TOKEN not in log and "AGE-SECRET-KEY" not in log and "<redacted>" in log
    assert TOKEN not in stdout and "AGE-SECRET-KEY" not in stdout


def test_a_traceback_left_by_an_earlier_run_on_the_same_pod_is_not_sealed_again(tmp_path):
    env, paths = _setup(tmp_path)
    paths.out.mkdir(parents=True, exist_ok=True)
    (paths.out / "entrypoint.log").write_text("ModuleNotFoundError from the previous attempt")
    assert _go(env, paths, Recorder()) == 0
    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    got = receive_output(paths.sealed / "result.age", report, tmp_path / "id", tmp_path / "local", decryptor=plain_decrypt)
    assert "entrypoint.log" not in got.files


def test_a_run_on_a_reused_pod_starts_from_an_empty_output_folder(tmp_path):
    # The trainer restores the checkpoint it finds in its output folder: an earlier run's must be gone.
    env, paths = _setup(tmp_path)
    (paths.out / "resume_checkpoint").mkdir(parents=True)
    (paths.out / "resume_checkpoint" / "adapter_model.safetensors").write_bytes(b"OLD-ADAPTER")
    (paths.out / "current_step.txt").write_text("100")
    (paths.out / "LTX23_old_FINAL.safetensors").write_bytes(b"OLD-WEIGHTS")
    (paths.out / "train_log.csv").write_text("step,loss\n100,0.4\n")

    seen = {}

    class Fresh(Recorder):
        def run(self, script, settings, env_name, run_dir, log_path, seconds_left):
            if script.name.startswith("train"):
                seen["leftovers"] = sorted(p.name for p in Path(settings["output_dir"]).iterdir())
            return super().run(script, settings, env_name, run_dir, log_path, seconds_left)

    assert _go(env, paths, Fresh()) == 0
    assert seen["leftovers"] == ["precache.log"]  # nothing from the earlier run was there for the trainer to resume
    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    got = receive_output(paths.sealed / "result.age", report, tmp_path / "id", tmp_path / "local", decryptor=plain_decrypt)
    assert "LTX23_old_FINAL.safetensors" not in got.files and "lora_step_50.safetensors" in got.files


def test_once_sealed_the_readable_outputs_leave_the_pod(tmp_path):
    env, paths = _setup(tmp_path)
    assert _go(env, paths, Recorder()) == 0
    for gone in (paths.out, paths.runs, paths.workdir / "in", paths.cache, paths.dataset):
        assert not gone.exists()
    assert (paths.sealed / "result.age").is_file()


def test_outputs_that_could_not_be_sealed_stay_as_the_only_copy_and_say_so(tmp_path, capsys):
    env, paths = _setup(tmp_path)

    @contextmanager
    def failing_encryptor(recipient, out_path):
        raise PackageError("age failed")
        yield  # pragma: no cover

    run_job(env, paths, Path("/opt/workers"), downloader=Recorder().download, runner=Recorder().run,
            encryptor=failing_encryptor, decryptor=plain_decrypt)
    assert (paths.out / "lora_step_50.safetensors").is_file()
    assert not paths.identity.exists() and not paths.dataset.exists() and not paths.cache.exists()
    assert '"event": "plaintext_kept"' in capsys.readouterr().out


def test_the_key_and_the_images_are_gone_before_training_starts(tmp_path, capsys):
    env, paths = _setup(tmp_path)
    seen = {}

    class Watcher(Recorder):
        def run(self, script, settings, env_name, run_dir, log_path, seconds_left):
            seen[script.name] = {"key": paths.identity.exists(), "images": paths.dataset.exists(),
                                 "archive": paths.archive.exists()}
            return super().run(script, settings, env_name, run_dir, log_path, seconds_left)

    assert _go(env, paths, Watcher()) == 0
    # The pre-cache still reads the images; the key and the archive are already gone by then.
    assert seen["precache_ltx23_worker.py"] == {"key": False, "images": True, "archive": False}
    assert seen["train_ltx23_worker.py"] == {"key": False, "images": False, "archive": False}
    printed = capsys.readouterr().out
    assert '"event": "key_wiped"' in printed and '"event": "dataset_wiped"' in printed


def test_a_krea2_job_runs_the_krea2_workers_and_keeps_only_the_curation_files(tmp_path):
    from feature_pipeline.infrastructure.remote_package import CURATION_REPORT

    src = tmp_path / "src"
    src.mkdir()
    (src / "a.png").write_bytes(png_bytes())
    (src / "a.txt").write_text("caption")
    (src / CURATION_REPORT).write_text(json.dumps({"images": {"a": {"score": 1.0, "file": "a.png"}}}))
    paths = PodPaths(tmp_path / "work", tmp_path / "shm")
    (paths.workdir / "in").mkdir(parents=True)
    pkg = package_dataset(src, [], "age1x", paths.archive, encryptor=plain_encrypt, include_curation=True)
    env = Envelope(IDENTITY, TOKEN, {
        "run_name": "t-001", "model": "krea2", "recipient": "age1user", "dataset_digest": pkg.manifest_digest,
        "max_runtime_hours": 4, "hf_repos": {"model": "org/krea"},
        "precache": {"target_area": 1638400}, "train": {"total_steps": 50, "lr": 1e-4},
    })
    seen_at_train: list[str] = []

    class KreaRecorder(Recorder):
        def run(self, script, settings, env_name, run_dir, log_path, seconds_left):
            if script.name == "train_worker.py":
                seen_at_train.extend(sorted(p.name for p in Path(settings["dataset_path"]).iterdir()))
            return super().run(script, settings, env_name, run_dir, log_path, seconds_left)

    rec = KreaRecorder()
    assert _go(env, paths, rec) == 0
    assert [r[0] for r in rec.runs] == ["precache_worker.py", "train_worker.py"]
    assert [(d.repo, d.allow) for d, _ in rec.downloads] == [("org/krea", None), ("org/krea", ["weights/*"])]
    # The images are gone before training; the loss weights the trainer reads are not.
    assert seen_at_train == [CURATION_REPORT]
    assert not paths.dataset.exists()  # and everything goes once the run ends


def test_an_unknown_model_is_bad_input():
    job = {"run_name": "r", "recipient": "x", "dataset_digest": "d", "max_runtime_hours": 1,
           "hf_repos": {}, "precache": {}, "train": {}, "model": "sdxl"}
    line = json.dumps({"identity": IDENTITY, "hf_token": TOKEN, "job": job})
    with pytest.raises(BadInput, match="unknown model"):
        read_envelope(io.StringIO(line + "\n"))

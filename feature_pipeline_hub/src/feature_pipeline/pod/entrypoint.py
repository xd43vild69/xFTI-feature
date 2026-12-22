"""Runs inside the pod: decrypt the dataset, fetch the model, pre-cache, train, seal, wipe.

Standard library only (plus `huggingface_hub`, imported lazily by the default downloader),
so the pod carries a handful of files and not the app. Secrets arrive as ONE JSON line on
stdin, never in argv, environment variables or the image, and the HF token is never
written to disk. The one thing that must exist as a file is the run's age identity, and it
is placed in /dev/shm (RAM) and removed as soon as the dataset is decrypted. The decrypted
images go once the pre-cache has read them; only the cache stays for training.

Whatever happens, the last steps run: seal what exists to the user's public key, then wipe.
A run that fails or hits the deadline still hands back its last checkpoint and its logs.

Exit codes: 0 finished, 1 a phase failed, 2 bad input, 3 deadline reached, 4 network too slow
(measured before the large downloads, so the orchestrator can destroy the pod and retry),
5 environment cannot run the job (e.g. torch has no kernels for this GPU; same remedy).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from feature_pipeline.infrastructure.remote_output import SealedOutput, seal_outputs, seal_resume_state
from feature_pipeline.infrastructure.remote_package import (
    Decryptor,
    Encryptor,
    CURATION_FILES,
    PackageError,
    age_decrypt,
    age_encrypt,
    extract_archive,
    manifest_digest,
)
from feature_pipeline.pod.checkpoint_ship import CheckpointShipper
from feature_pipeline.pod.env_report import evaluate, gather_env
from feature_pipeline.pod.model_plan import Download, plan
from feature_pipeline.pod.network_probe import ProbeError, ProbeReport, run_probe

EXIT_OK, EXIT_FAILED, EXIT_BAD_INPUT, EXIT_DEADLINE, EXIT_SLOW_NETWORK, EXIT_BAD_ENV = 0, 1, 2, 3, 4, 5
# (pre-cache worker, train worker) per model, relative to workers/. A job without "model" predates
# Krea 2 on the pod, so it is LTX.
WORKERS = {
    "ltx23": ("precache_ltx23_worker.py", "train_ltx23_worker.py"),
    "krea2": ("precache_worker.py", "train_worker.py"),
}
INTERRUPT_GRACE_SECONDS = 180  # the trainer checkpoints on SIGINT; give it time to write
POLL_SECONDS = 2.0


class BadInput(Exception):
    """The envelope is missing or malformed. The message never echoes its content."""


@dataclass(frozen=True)
class Envelope:
    identity: str
    hf_token: str
    job: dict[str, Any]


@dataclass(frozen=True)
class PodPaths:
    workdir: Path  # container disk: model, cache, outputs
    shm: Path  # RAM: decrypted dataset and the identity

    @property
    def archive(self) -> Path:
        return self.workdir / "in" / "dataset.age"

    @property
    def resume(self) -> Path:
        return self.workdir / "in" / "resume.age"

    @property
    def identity(self) -> Path:
        return self.shm / "identity.txt"

    @property
    def dataset(self) -> Path:
        return self.shm / "dataset"

    @property
    def model(self) -> Path:
        return self.workdir / "model"

    @property
    def cache(self) -> Path:
        return self.workdir / "cache"

    @property
    def out(self) -> Path:
        return self.workdir / "out"

    @property
    def sealed(self) -> Path:
        return self.workdir / "sealed"

    @property
    def runs(self) -> Path:
        return self.workdir / "runs"


@dataclass(frozen=True)
class WorkerResult:
    exit_code: int
    timed_out: bool = False


Downloader = Callable[[Download, Path, str], None]
WorkerRunner = Callable[[Path, dict[str, Any], str, Path, Path, float], WorkerResult]
Clock = Callable[[], float]
Prober = Callable[[list[Download], str, float, float, float], ProbeReport]
EnvGatherer = Callable[[PodPaths], dict[str, Any]]


def default_env_gatherer(paths: PodPaths) -> dict[str, Any]:
    return gather_env(paths.workdir, paths.shm)


def default_prober(downloads: list[Download], token: str, min_mbps: float, max_fraction: float,
                   seconds_left: float) -> ProbeReport:
    return run_probe(downloads, token, min_mbps=min_mbps, max_fraction=max_fraction, seconds_left=seconds_left)


# ── Input ────────────────────────────────────────────────────────────────────


def read_envelope(stream: TextIO) -> Envelope:
    line = stream.readline()
    try:
        data = json.loads(line)
        identity, token, job = str(data["identity"]), str(data["hf_token"]), data["job"]
    except (ValueError, KeyError, TypeError) as e:
        raise BadInput("stdin must carry one JSON line with identity, hf_token and job") from e
    if "AGE-SECRET-KEY-" not in identity or not token or not isinstance(job, dict):
        raise BadInput("the envelope is incomplete")
    for key in ("run_name", "recipient", "dataset_digest", "max_runtime_hours", "hf_repos", "precache", "train"):
        if key not in job:
            raise BadInput(f"job is missing '{key}'")
    if job.get("model", "ltx23") not in WORKERS:
        raise BadInput("job names an unknown model")
    return Envelope(identity, token, job)


# ── Defaults for the real pod ────────────────────────────────────────────────


def default_downloader(item: Download, dest: Path, token: str) -> None:
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found,unused-ignore]

    snapshot_download(
        repo_id=item.repo, local_dir=str(dest), token=token, max_workers=4,
        allow_patterns=item.allow, ignore_patterns=item.ignore,
    )


def default_worker_runner(
    script: Path, settings: dict[str, Any], env_name: str, run_dir: Path, log_path: Path, seconds_left: float
) -> WorkerResult:
    """Run a worker as its own process group; on the deadline, interrupt it so it checkpoints."""
    run_dir.mkdir(parents=True, exist_ok=True)
    settings_path = run_dir / "settings.json"
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    python = os.environ.get("XFTI_WORKER_PYTHON", sys.executable)
    # Workers must not inherit the secrets this process was handed.
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env[env_name] = str(settings_path)
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            [python, "-u", str(script)], cwd=str(script.parent), env=env,
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        )
        deadline = time.monotonic() + seconds_left
        timed_out = False
        while proc.poll() is None:
            if time.monotonic() >= deadline and not timed_out:
                timed_out = True
                os.killpg(proc.pid, signal.SIGINT)
                deadline = time.monotonic() + INTERRUPT_GRACE_SECONDS
            elif time.monotonic() >= deadline and timed_out:
                os.killpg(proc.pid, signal.SIGKILL)
            time.sleep(POLL_SECONDS)
    return WorkerResult(proc.returncode, timed_out)


# ── The job ──────────────────────────────────────────────────────────────────


def _emit(event: str, **fields: Any) -> None:
    """One JSON line per event: phase names and counts, never filenames or captions."""
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)


def _write_status(paths: PodPaths, status: dict[str, Any]) -> None:
    tmp = paths.workdir / "status.json.tmp"
    tmp.write_text(json.dumps(status, sort_keys=True), encoding="utf-8")
    tmp.replace(paths.workdir / "status.json")


def _clear_previous_run(paths: PodPaths) -> None:
    """Start from an empty output folder, so a reused pod never carries an earlier run into this one.

    The trainer restores whatever checkpoint it finds in its output folder, so without this a second
    run on the same pod would silently continue the first one's LoRA instead of starting from step 0;
    its CSV logs append, and the seal would pick up the old weights and logs as if they were new.
    """
    if not paths.out.is_dir():
        return
    for child in paths.out.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _wipe(paths: PodPaths) -> None:
    # Identity first: it is the only key to the dataset archive still on disk.
    paths.identity.unlink(missing_ok=True)
    # The cache is not harmless leftovers: VAE latents decode back into the training images.
    for d in (paths.dataset, paths.cache):
        shutil.rmtree(d, ignore_errors=True)


def _wipe_dataset_after_precache(paths: PodPaths, keep: tuple[str, ...]) -> None:
    """Remove the decrypted dataset, except the named files at its root (which hold no pixels)."""
    if not keep:
        shutil.rmtree(paths.dataset, ignore_errors=True)
        return
    if not paths.dataset.is_dir():
        return
    for child in paths.dataset.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        elif child.name not in keep:
            child.unlink(missing_ok=True)


def _forget_key(paths: PodPaths) -> None:
    """The run's key and the archives only it opens. `_wipe` repeats the key's removal in case a
    phase failed before this point."""
    paths.identity.unlink(missing_ok=True)
    paths.archive.unlink(missing_ok=True)
    paths.resume.unlink(missing_ok=True)
    _emit("key_wiped")


def _holds_files(folder: Path) -> bool:
    return folder.is_dir() and any(p.is_file() for p in folder.rglob("*"))


def _wipe_plaintext_outputs(paths: PodPaths) -> None:
    """Once sealed, the readable copies go: the LoRA (it reproduces the person), its checkpoints,
    the logs and the settings. Only the sealed files stay, for the orchestrator to download.

    Never called when sealing failed: then `out/` holds the only copy of the work, and the pod is
    still the user's to rescue it from (the orchestrator cleans or destroys it afterwards).
    """
    for d in (paths.out, paths.runs, paths.workdir / "in"):
        shutil.rmtree(d, ignore_errors=True)


def run_job(
    env: Envelope,
    paths: PodPaths,
    workers_dir: Path,
    *,
    downloader: Downloader = default_downloader,
    runner: WorkerRunner = default_worker_runner,
    clock: Clock = time.monotonic,
    encryptor: Encryptor = age_encrypt,
    decryptor: Decryptor = age_decrypt,
    prober: Prober = default_prober,
    env_gatherer: EnvGatherer = default_env_gatherer,
) -> int:
    job = env.job
    started = clock()
    deadline = started + float(job["max_runtime_hours"]) * 3600
    outcome = {"phase": "start", "ok": False, "timed_out": False, "stopped_early": False}
    code = EXIT_FAILED

    for d in (paths.workdir, paths.shm, paths.out, paths.runs):
        d.mkdir(parents=True, exist_ok=True)
    paths.shm.chmod(0o700)
    _clear_previous_run(paths)

    def left() -> float:
        return max(0.0, deadline - clock())

    def phase(name: str) -> None:
        outcome["phase"] = name
        _emit("phase", name=name, seconds_left=int(left()))
        _write_status(paths, outcome)

    try:
        paths.identity.write_text(env.identity, encoding="utf-8")
        paths.identity.chmod(0o600)

        # Present in the job when the orchestrator wants the environment judged and reported.
        if job.get("check_env"):
            phase("env")
            info = env_gatherer(paths)
            problems = evaluate(info, archive_bytes=paths.archive.stat().st_size if paths.archive.is_file() else 0,
                                min_free_disk_gb=float(job.get("min_free_disk_gb", 0)),
                                min_ram_gb=float(job.get("min_ram_gb", 0)))
            _emit("env", **info, problems=[{"level": p.level, "id": p.id, "message": p.message} for p in problems])
            if any(p.level == "fail" for p in problems):
                _emit("failed", phase="env", reason="environment")
                code = EXIT_BAD_ENV
                return code

        phase("decrypt")
        manifest = extract_archive(paths.archive, paths.identity, paths.dataset, decryptor=decryptor)
        if manifest_digest(manifest) != job["dataset_digest"]:
            raise PackageError("the dataset is not the one that was sent")
        _emit("dataset", files=len(manifest["files"]))  # type: ignore[arg-type]

        resume = job.get("resume")
        if resume:
            # Before the long downloads: a state that is not the one that was sent should cost nothing.
            phase("resume")
            state = extract_archive(paths.resume, paths.identity, paths.out, decryptor=decryptor)
            if manifest_digest(state) != resume["digest"]:
                raise PackageError("the resume state is not the one that was sent")
            _emit("resume", step=resume.get("step"), files=len(state["files"]))  # type: ignore[arg-type]

        # Everything encrypted to the run's key is open now: the key has nothing left to do, so it
        # goes before the hours of download and training rather than at the end.
        _forget_key(paths)

        model = str(job.get("model", "ltx23"))
        precache_worker, train_worker = WORKERS[model]
        stop_after = job.get("stop_after", "full")
        stage1, stage2 = plan(model, job["hf_repos"])
        # Present in the job only when the user set a minimum; absent means "do not probe".
        if "min_download_mbps" in job:
            phase("probe")
            probe = prober(stage1 if stop_after == "precache" else stage1 + stage2,
                           env.hf_token,
                           float(job["min_download_mbps"]), float(job.get("max_download_fraction", 0.5)), left())
            _emit("probe", mbps=round(probe.mbps, 1), total_gb=round(probe.total_bytes / 1e9, 1),
                  estimated_minutes=round(probe.estimated_seconds / 60), approximate=probe.approximate)
            if not probe.ok:
                _emit("failed", phase="probe", reason="slow_network", detail=probe.reason)
                code = EXIT_SLOW_NETWORK
                return code
        phase("download-precache")
        for item in stage1:
            downloader(item, paths.model, env.hf_token)

        shared = {"model_id": str(paths.model), "dataset_path": str(paths.dataset), "cache_dir": str(paths.cache)}
        phase("precache")
        r = runner(workers_dir / precache_worker, {**job["precache"], **shared},
                   "PRECACHE_SETTINGS_PATH", paths.runs / "precache", paths.out / "precache.log", left())
        if r.timed_out or r.exit_code != 0:
            outcome["timed_out"] = r.timed_out
            raise _PhaseFailed("precache", r)
        # Both trainers read only the cache, never the images: keeping them through the download and
        # the training would only leave them exposed for longer. Krea 2's also reads its per-image
        # loss weights from the dataset folder (krea2.curation.load_weights), so those files stay.
        _wipe_dataset_after_precache(paths, keep=CURATION_FILES if model == "krea2" else ())
        _emit("dataset_wiped")

        if stop_after == "precache":
            # A validation run: network, environment and encryption are proven; nothing trains.
            _emit("stopped", after="precache")
            outcome.update(ok=True, stopped_early=True)
            code = EXIT_OK
            return code

        phase("download-train")
        for item in stage2:
            downloader(item, paths.model, env.hf_token)

        phase("train")
        shipper = None
        if job.get("stream_checkpoints"):
            shipper = CheckpointShipper(paths.out, paths.sealed, job["recipient"], _emit, encryptor=encryptor)
            shipper.start()
        try:
            r = runner(workers_dir / train_worker, {**job["train"], **shared, "output_dir": str(paths.out)},
                       "TRAIN_SETTINGS_PATH", paths.runs / "train", paths.out / "train.log", left())
        finally:
            if shipper is not None:
                shipper.stop()
        if r.timed_out or r.exit_code != 0:
            outcome["timed_out"] = r.timed_out
            raise _PhaseFailed("train", r)
        outcome["ok"] = True
        code = EXIT_OK
    except _PhaseFailed as e:
        _emit("failed", phase=e.phase, exit_code=e.result.exit_code, timed_out=e.result.timed_out)
        code = EXIT_DEADLINE if e.result.timed_out else EXIT_FAILED
    except Exception as e:  # noqa: BLE001 - anything else must still leave a record and seal it
        _emit("failed", phase=outcome["phase"], reason=type(e).__name__)
        _record_failure(paths, env, e)
        code = EXIT_FAILED
    finally:
        sealed = None
        resume_ok = True
        try:
            sealed = _seal(env, paths, partial=not outcome["ok"] or bool(outcome["stopped_early"]), encryptor=encryptor)
            if job.get("keep_resume_state"):
                resume_ok = _seal_resume(env, paths, encryptor)
        finally:
            # Whatever sealing did, the key and the decrypted data go: this must not depend on it.
            _wipe(paths)
            if (sealed is not None and resume_ok) or not _holds_files(paths.out):
                _wipe_plaintext_outputs(paths)
            else:
                _emit("plaintext_kept", reason="sealing failed: the outputs stay unencrypted on the pod")
        outcome.update(phase="done", exit_code=code, sealed=sealed.file if sealed else None)
        _write_status(paths, outcome)
        _emit("done", exit_code=code, sealed=bool(sealed))
    return code


def _redact(text: str, env: Envelope) -> str:
    """The traceback goes into the sealed result, so nothing the pod was handed may be in it."""
    secrets = [env.hf_token, *(line.strip() for line in env.identity.splitlines() if line.strip() and not line.startswith("#"))]
    for secret in secrets:
        if secret:
            text = text.replace(secret, "<redacted>")
    return text


def _record_failure(paths: PodPaths, env: Envelope, exc: BaseException) -> None:
    """Why the run failed, in a file the seal picks up: sealed to the user's key like the rest.

    Without it an unexpected error left only an empty folder, and sealing failed with "nothing to
    seal", which hid the real cause.
    """
    import traceback

    try:
        paths.out.mkdir(parents=True, exist_ok=True)
        text = "".join(traceback.format_exception(exc))
        with (paths.out / "entrypoint.log").open("a", encoding="utf-8") as f:
            f.write(f"phase failed: {type(exc).__name__}\n{_redact(text, env)}\n")
    except OSError:
        pass  # the failure is already reported by its event; a full disk must not hide it


class _PhaseFailed(Exception):
    def __init__(self, phase: str, result: WorkerResult) -> None:
        super().__init__(phase)
        self.phase = phase
        self.result = result


def _seal(env: Envelope, paths: PodPaths, *, partial: bool, encryptor: Encryptor) -> SealedOutput | None:
    """Seal to the user's PUBLIC key. A failed run still returns its last checkpoint and logs."""
    paths.sealed.mkdir(parents=True, exist_ok=True)
    dest = paths.sealed / "result.age"
    try:
        report = seal_outputs(paths.out, env.job["recipient"], dest, latest_only=partial, require_weights=not partial,
                              encryptor=encryptor)
    except (PackageError, OSError) as e:
        _emit("seal_failed", reason=type(e).__name__)
        return None
    (paths.sealed / "report.json").write_text(report.to_json(), encoding="utf-8")
    _emit("sealed", report=json.loads(report.to_json()))
    return report


def _seal_resume(env: Envelope, paths: PodPaths, encryptor: Encryptor) -> bool:
    """A second, separate file: a result that downloads fine must not wait on the larger resume state.

    False only when there was state to seal and sealing it failed: it then exists nowhere else.
    """
    paths.sealed.mkdir(parents=True, exist_ok=True)
    try:
        report = seal_resume_state(paths.out, env.job["recipient"], paths.sealed / "resume.age", encryptor=encryptor)
    except (PackageError, OSError) as e:
        _emit("resume_seal_failed", reason=type(e).__name__)
        return False
    if report is not None:
        _emit("resume_sealed", report=json.loads(report.to_json()))
    return True


def main() -> int:
    try:
        env = read_envelope(sys.stdin)
    except BadInput as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    paths = PodPaths(Path(os.environ.get("XFTI_WORKDIR", "/workspace")), Path(os.environ.get("XFTI_SHM", "/dev/shm/xfti")))
    workers = Path(os.environ.get("XFTI_WORKERS_DIR", "/opt/xfti/workers"))
    return run_job(env, paths, workers)


if __name__ == "__main__":
    raise SystemExit(main())

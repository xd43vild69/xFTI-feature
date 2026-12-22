"""The whole run, as a sequence that always ends with the pod destroyed and recorded.

preflight (done by the caller) -> package -> [pod -> upload -> bootstrap -> entrypoint ->
download -> verify] x attempts -> destroy and confirm -> audit.

The invariants this file exists to keep:
  * a pod this tool created is destroyed on every path out (success, failure, exception), and
    "destroyed" means the provider says it is gone, not that a call returned. A pod the user
    created and handed over (`Deps.manage_pods = False`) is the opposite: it is never stopped,
    destroyed or retried here, and the result says so loudly;
  * the one exception is a result that could not be downloaded and the user declined the
    destruction: then the pod is kept, loudly, because it holds the only copy;
  * a LoRA counts as a result only after `receive_output` verified and opened it;
  * secrets exist in this module only as the envelope string handed to `session.run`.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from feature_pipeline.domain.remote_config import RemoteRunConfig
from feature_pipeline.infrastructure.remote_code_bundle import Bundle, build_bundle
from feature_pipeline.infrastructure.remote_output import ReceivedOutput, SealedOutput, receive_output
from feature_pipeline.infrastructure.remote_package import (
    Decryptor,
    EphemeralKey,
    Encryptor,
    PackageError,
    age_decrypt,
    age_encrypt,
    generate_ephemeral_key,
    package_dataset,
    write_archive,
)
from feature_pipeline.orchestrator import job as jobmod
from feature_pipeline.orchestrator.audit import AuditRecord, append_record
from feature_pipeline.orchestrator.checkpoints import CheckpointFetcher
from feature_pipeline.orchestrator.destroy import destroy_and_confirm
from feature_pipeline.orchestrator.interfaces import Events, Pod, RemoteSession, RunpodClient, SessionFactory
from feature_pipeline.orchestrator.watchdog import Watchdog

# Entrypoint exit codes (see pod/entrypoint.py).
EXIT_OK, EXIT_FAILED, EXIT_BAD_INPUT, EXIT_DEADLINE, EXIT_SLOW_NETWORK, EXIT_BAD_ENV = 0, 1, 2, 3, 4, 5
RETRYABLE = {EXIT_SLOW_NETWORK: "slow_network", EXIT_BAD_ENV: "bad_environment"}
NOT_READY = "pod_not_ready"  # also retried: the next pod may land on a healthier host


class OrchestrationError(Exception):
    """Something the run cannot continue from; the message never contains a secret."""


class PodNotReady(OrchestrationError):
    pass


@dataclass
class Deps:
    client: RunpodClient
    sessions: SessionFactory
    env: Mapping[str, str]
    # False when the user created the pod: no watchdog, no destruction, one attempt.
    manage_pods: bool = True
    encryptor: Encryptor = age_encrypt
    decryptor: Decryptor = age_decrypt
    keygen: Callable[[], EphemeralKey] = generate_ephemeral_key
    bundle_builder: Callable[[Path], Bundle] = build_bundle
    # Asked when a result cannot be downloaded: may the pod be destroyed anyway? The default
    # keeps the pod, because destroying the only copy is the one irreversible mistake here.
    confirm: Callable[[str], bool] = lambda _prompt: False
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    ready_timeout_seconds: float = 900.0
    poll_seconds: float = 5.0
    download_attempts: int = 3
    watchdog_poll_seconds: float = 5.0
    on_event: Callable[[dict[str, object]], None] = lambda _e: None


@dataclass
class RunResult:
    outcome: str
    received: ReceivedOutput | None = None
    resume_dir: Path | None = None  # where the state to continue this run was saved, if it was
    pod_ids: list[str] = field(default_factory=list)
    destruction_confirmed: bool = False
    kept_pod: str | None = None
    left_running: list[str] = field(default_factory=list)  # pods handed over by the user, still billing
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.outcome == "completed" and self.received is not None


@dataclass
class _Attempt:
    outcome: str  # "completed" | "failed" | "deadline" | retryable name | "error"
    events: Events
    received: ReceivedOutput | None = None
    resume: ReceivedOutput | None = None
    keep_pod: bool = False
    notes: list[str] = field(default_factory=list)


def parse_event_line(line: str) -> dict[str, object] | None:
    """The pod's JSON event in one line of its output, or None.

    Progress bars write with carriage returns and no newline, so the next event can arrive with
    that residue glued in front of it. The pod writes its events with sorted keys, so "event" is not
    always the first one (`{"bnb_nf4": ..., "event": "env"}`): the event is whichever JSON object in
    the line has an "event" key, wherever it starts. Anything else is ignored: it may be download chatter.
    """
    decoder = json.JSONDecoder()
    start = line.find("{")
    while start >= 0:
        try:
            value, _end = decoder.raw_decode(line, start)
        except ValueError:
            value = None
        if isinstance(value, dict) and "event" in value:
            return value
        start = line.find("{", start + 1)
    return None


def _wait_ready(client: RunpodClient, pod: Pod, d: Deps) -> Pod:
    start = d.clock()
    while d.clock() - start < d.ready_timeout_seconds:
        current = client.get_pod(pod.id)
        if current is not None and current.status == "running" and current.host:
            return current
        d.sleep(d.poll_seconds)
    raise PodNotReady("the pod did not become ready in time")


def _remote(session: RemoteSession, command: str, what: str, *, stdin_text: str | None = None,
            on_line: Callable[[str], None] | None = None) -> int:
    code = session.run(command, stdin_text=stdin_text, on_line=on_line)
    if code != 0 and stdin_text is None:
        raise OrchestrationError(f"{what} failed (exit {code})")
    return code


def _stage_and_run(session: RemoteSession, config: RemoteRunConfig, bundle: Bundle, archive: Path,
                   envelope: str, events: Events, d: Deps, watchdog: Watchdog | None,
                   fetcher: CheckpointFetcher | None = None, resume: Path | None = None) -> int:
    _remote(session, jobmod.prepare_command(), "preparing the pod")
    session.upload(bundle.path, jobmod.REMOTE_BUNDLE)

    seen: list[str] = []
    _remote(session, jobmod.hash_command(), "hashing the code bundle", on_line=seen.append)
    if not any(line.split()[:1] == [bundle.sha256] for line in seen):
        raise OrchestrationError("the code bundle on the pod does not match what was sent")
    _remote(session, jobmod.extract_command(), "extracting the code bundle")

    session.upload(archive, jobmod.REMOTE_ARCHIVE)
    if resume is not None:
        session.upload(resume, jobmod.REMOTE_RESUME)
    # No secret is on the pod yet, so its output (apt, pip) is safe to keep: without it a failed
    # bootstrap says only "exit 1" and the only way to learn why is to pay for another pod.
    tail: deque[str] = deque(maxlen=15)
    code = session.run(jobmod.bootstrap_command(config), stdin_text=None, on_line=tail.append)
    if code != 0:
        raise OrchestrationError(f"bootstrap failed (exit {code}); last output: " + " | ".join(tail))

    def on_line(line: str) -> None:
        event = parse_event_line(line)
        if event is not None:
            events.lines.append(event)
            d.on_event(event)
            if fetcher is not None:
                fetcher.submit(event)

    # The pod's own limit starts now, not at creation: move the local timer with it.
    if watchdog is not None:
        watchdog.rearm(config.runpod.max_runtime_hours * 3600 + jobmod.WATCHDOG_MARGIN_SECONDS)
    code = session.run(jobmod.entrypoint_command(), stdin_text=envelope, on_line=on_line)
    if watchdog is not None:
        watchdog.rearm(jobmod.WATCHDOG_DOWNLOAD_SECONDS)
    return code


def _download_result(session: RemoteSession, events: Events, identity: Path, dest: Path,
                     config: RemoteRunConfig, d: Deps, workdir: Path, *, event_name: str = "sealed",
                     remote: str = jobmod.REMOTE_SEALED, what: str = "result") -> tuple[ReceivedOutput | None, list[str]]:
    sealed_event = events.find(event_name)
    if sealed_event is None:
        return None, [f"the pod sealed no {what}"]
    report = SealedOutput.from_json(json.dumps(sealed_event["report"]))
    local = workdir / f"{what}.age"
    last = ""
    for i in range(d.download_attempts):
        try:
            session.download(remote, local)
            received = receive_output(local, report, identity, dest, decryptor=d.decryptor)
            return received, []
        except (PackageError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
            if i < d.download_attempts - 1:
                d.sleep(d.poll_seconds)
    return None, [f"could not download and verify the {what} after {d.download_attempts} attempts ({last})"]


def execute_run(config: RemoteRunConfig, d: Deps) -> RunResult:
    started = d.now()
    clock_start = d.clock()
    token = d.env.get(config.huggingface.token_env, "").strip()
    if not token:
        raise OrchestrationError(f"{config.huggingface.token_env} is not set")

    # Refuse now, not after hours of GPU time: receive_output will not mix a result into a used folder.
    dest_check = Path(config.output.dir).expanduser() / config.run.name
    if dest_check.exists() and any(dest_check.iterdir()):
        raise OrchestrationError(f"{dest_check} already holds files; the result would have nowhere to go. "
                                 "Move it or pick another run name")

    result = RunResult(outcome="failed")
    cost = 0.0
    gpu = ""
    mbps: float | None = None
    workdir = Path(tempfile.mkdtemp(prefix="xfti-run-"))
    workdir.chmod(0o700)
    try:
        key = d.keygen()
        archive = workdir / "dataset.age"
        package = package_dataset(Path(config.dataset.path).expanduser(), config.dataset.exclude,
                                  key.recipient, archive, encryptor=d.encryptor,
                                  include_curation=config.run.model == "krea2")
        names_file = _save_names(Path(config.output.dir).expanduser() / config.run.name, package.names)
        result.notes.append(f"the pod sees the dataset under opaque names; {names_file.name} maps them back "
                            f"({package.scrubbed_images} image(s) had metadata removed)")
        resume_archive: Path | None = None
        resume_info: dict[str, object] | None = None
        if config.run.resume_from:
            resume_archive, resume_info = _package_resume(config, key.recipient, workdir, d)
        bundle = d.bundle_builder(workdir / "xfti.tar")
        identity_file = Path(config.crypto.age_identity).expanduser()
        dest = Path(config.output.dir).expanduser() / config.run.name
        envelope = json.dumps({"identity": key.identity, "hf_token": token,
                               "job": jobmod.build_job(config, package.manifest_digest, resume_info)})

        # A pod handed over by the user cannot be replaced by another one, so there is one attempt.
        attempts = config.runpod.max_attempts if d.manage_pods else 1
        for attempt in range(1, attempts + 1):
            attempt_result, pod, pod_cost = _one_attempt(config, d, attempt, bundle, archive,
                                                         envelope, identity_file, dest, workdir, resume_archive)
            cost += pod_cost
            if pod is not None:
                result.pod_ids.append(pod.id)
                gpu = pod.gpu or gpu
            probe = attempt_result.events.find("probe")
            if probe and isinstance(probe.get("mbps"), (int, float)):
                mbps = float(probe["mbps"])  # type: ignore[arg-type]
            result.notes += attempt_result.notes
            result.outcome, result.received = attempt_result.outcome, attempt_result.received
            if attempt_result.resume is not None:
                result.resume_dir = attempt_result.resume.directory
            if attempt_result.keep_pod and pod is not None:
                result.kept_pod = pod.id
            if not d.manage_pods and pod is not None:
                result.left_running.append(pod.id)
            if attempt_result.outcome not in (*RETRYABLE.values(), NOT_READY):
                break
        else:
            result.notes.append(f"gave up after {attempts} attempt(s)")
    except PackageError as e:
        result.outcome, result.notes = "failed", [f"packaging failed: {e}"]
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        # Every attempt destroys its own pod; ask the provider once more at the end.
        if d.manage_pods:
            result.destruction_confirmed = result.kept_pod is None and not _survivors(d.client, result.pod_ids)
        else:
            result.notes.append("the pod was created by you and is STILL RUNNING and billing: "
                                "destroy it in the RunPod console when you are done")
        record = AuditRecord(
            run_name=config.run.name, started_at=started.isoformat(), outcome=result.outcome,
            attempts=len(result.pod_ids), pod_ids=result.pod_ids, gpu=gpu,
            duration_seconds=round(d.clock() - clock_start, 1), cost_estimate_usd=round(cost, 2),
            download_mbps=mbps, lora_files=dict(result.received.files) if result.received else {},
            manifest_digest=result.received.manifest_digest if result.received else "",
            pod_destroyed=d.manage_pods and result.kept_pod is None,
            destruction_confirmed=result.destruction_confirmed,
            notes=result.notes,
        )
        append_record(Path(config.safety.audit_log), record)
    return result


def _save_names(dest: Path, names: Mapping[str, str]) -> Path:
    """Beside the result, like `.checkpoints` and `.resume`, and readable only by the user.

    `dest` itself must stay empty until the result arrives (receive_output refuses a used folder).
    """
    path = dest.with_name(dest.name + ".names.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(dict(names), f, indent=1, sort_keys=True, ensure_ascii=False)
    os.chmod(path, 0o600)
    return path


def _clean_pod(session: RemoteSession, attempt: _Attempt, events: Events, pod: Pod | None) -> list[str]:
    """Second pass, after the entrypoint's own wipe: remove what the run left, keeping only what
    has not reached this machine yet. Runs on every pod, destroyed or not; on one the user created
    it is the only thing that clears it."""
    keep_sealed = ((events.find("sealed") is not None and attempt.received is None)
                   or (events.find("resume_sealed") is not None and attempt.resume is None))
    keep_outputs = events.find("plaintext_kept") is not None
    notes = []
    try:
        code = session.run(jobmod.cleanup_command(keep_sealed=keep_sealed, keep_outputs=keep_outputs))
    except OSError:
        code = -1
    where = f"pod {pod.id}" if pod is not None else "the pod"
    if code != 0:
        notes.append(f"{where} could not be cleaned (exit {code}): destroy it, it may still hold run files")
    if keep_outputs:
        notes.append(f"{where} could not seal its outputs, so they were LEFT UNENCRYPTED in "
                     f"{jobmod.REMOTE_WORKDIR}/out as the only copy: rescue them or destroy the pod")
    return notes


def _package_resume(config: RemoteRunConfig, recipient: str, workdir: Path, d: Deps) -> tuple[Path, dict[str, object]]:
    """Encrypt the state of an earlier run for the pod. Returns the archive and what the job says about it."""
    root = Path(config.run.resume_from).expanduser()
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())
    if not files:
        raise PackageError(f"{root} holds no resume state")
    dest = workdir / "resume.age"
    digest, _ = write_archive(root, files, recipient, dest, encryptor=d.encryptor)
    step = int((root / "current_step.txt").read_text(encoding="utf-8").strip())
    return dest, {"digest": digest, "step": step}


def _survivors(client: RunpodClient, pod_ids: list[str]) -> list[str]:
    alive = []
    for pid in pod_ids:
        try:
            if client.get_pod(pid) is not None:
                alive.append(pid)
        except Exception:  # noqa: BLE001 - cannot tell: treat as alive
            alive.append(pid)
    return alive


def _one_attempt(config: RemoteRunConfig, d: Deps, attempt: int, bundle: Bundle, archive: Path,
                 envelope: str, identity: Path, dest: Path, workdir: Path,
                 resume_archive: Path | None = None) -> tuple[_Attempt, Pod | None, float]:
    events = Events()
    pod: Pod | None = None
    watchdog: Watchdog | None = None
    session: RemoteSession | None = None
    started = d.clock()
    out = _Attempt("error", events)
    stream_notes: list[str] = []
    try:
        pod = d.client.create_pod(jobmod.pod_spec(config, attempt))
        if d.manage_pods:
            watchdog = Watchdog(d.client, pod.id, d.ready_timeout_seconds + jobmod.WATCHDOG_SETUP_SECONDS,
                                poll_seconds=d.watchdog_poll_seconds).start()
        pod = _wait_ready(d.client, pod, d)
        session = d.sessions.open(pod)
        fetcher = None
        if config.output.stream_checkpoints:
            fetcher = CheckpointFetcher(
                session, identity, dest.with_name(dest.name + ".checkpoints"), workdir, d.decryptor,
                attempts=d.download_attempts, sleep=d.sleep, retry_seconds=d.poll_seconds, on_event=d.on_event)
        try:
            code = _stage_and_run(session, config, bundle, archive, envelope, events, d, watchdog, fetcher, resume_archive)
        finally:
            if fetcher is not None:
                fetcher.close()  # the announced checkpoints land before the final download starts
                if fetcher.received:
                    saved_in = dest.with_name(dest.name + ".checkpoints")
                    stream_notes.append(f"{len(fetcher.received)} LoRA checkpoint(s) were downloaded during training "
                                        f"into {saved_in}")
                stream_notes.extend(fetcher.problems)

        if code in RETRYABLE:
            out = _Attempt(RETRYABLE[code], events, notes=[f"attempt {attempt}: {RETRYABLE[code]}"])
        elif code != EXIT_OK and code in (EXIT_FAILED, EXIT_DEADLINE) and not config.safety.download_on_failure:
            name = {EXIT_FAILED: "failed", EXIT_DEADLINE: "deadline"}[code]
            out = _Attempt(name, events, notes=["safety.download_on_failure is off: the partial result is not "
                                                "downloaded and goes with the pod"])
        elif code in (EXIT_OK, EXIT_FAILED, EXIT_DEADLINE):
            received, problems = _download_result(session, events, identity, dest, config, d, workdir)
            name = {EXIT_OK: "completed", EXIT_FAILED: "failed", EXIT_DEADLINE: "deadline"}[code]
            if received is None and code == EXIT_OK:
                name = "failed"
            out = _Attempt(name, events, received, notes=problems)
            if received is not None and events.find("resume_sealed") is not None:
                # Separate and not fatal: the LoRA is already safe here; this only enables continuing it.
                resume_dir = dest.with_name(dest.name + ".resume")
                got, resume_problems = _download_result(
                    session, events, identity, resume_dir, config, d, workdir,
                    event_name="resume_sealed", remote=jobmod.REMOTE_RESUME_SEALED, what="resume state")
                out.resume = got
                out.notes += [f"{p} (the LoRA itself is fine; this run cannot be continued)" for p in resume_problems]
            if received is None and events.find("sealed") is not None and d.manage_pods:
                prompt = (f"The result of {config.run.name} could not be downloaded or verified. "
                          "Destroying the pod now would lose it. Destroy anyway?")
                if config.safety.confirm_before_destroy_on_download_error and not d.confirm(prompt):
                    out.keep_pod = True
                    out.outcome = "pod_kept"
                    out.notes.append(f"pod {pod.id} was KEPT with the only copy and bills ${pod.cost_per_hour:.2f}/hour "
                                     "until destroyed (no timer runs on it now); destroy it with `sweep` when done")
        else:
            out = _Attempt("failed", events, notes=[f"entrypoint exited with {code}"])
    except PodNotReady as e:
        out = _Attempt(NOT_READY, events, notes=[f"attempt {attempt}: {e}"])
    except (OrchestrationError, OSError, PackageError) as e:
        out = _Attempt("error", events, notes=[f"attempt {attempt}: {type(e).__name__}: {e}"])
    finally:
        if session is not None:
            out.notes += _clean_pod(session, out, events, pod)
            try:
                session.close()
            except OSError:
                pass
        if watchdog is not None:
            watchdog.cancel()
        if pod is not None and not out.keep_pod and d.manage_pods:
            if not destroy_and_confirm(d.client, pod.id, sleep=d.sleep):
                out.notes.append(f"pod {pod.id} COULD NOT BE CONFIRMED DESTROYED; run `sweep` now")
    out.notes += stream_notes
    hours = (d.clock() - started) / 3600
    return out, pod, hours * (pod.cost_per_hour if pod else 0.0)

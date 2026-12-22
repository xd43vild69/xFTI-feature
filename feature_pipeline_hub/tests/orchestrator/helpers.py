"""Fakes for the orchestrator: a provider, and a pod that runs the REAL entrypoint in-process."""

import contextlib
import io
import json
import shlex
import shutil
import struct
from contextlib import contextmanager
from pathlib import Path

from feature_pipeline.domain.remote_config import RemoteRunConfig
from feature_pipeline.infrastructure.remote_code_bundle import Bundle
from feature_pipeline.infrastructure.remote_package import EphemeralKey, sha256_file
from feature_pipeline.orchestrator.interfaces import Pod, PodSpec
from feature_pipeline.orchestrator.run import Deps
from feature_pipeline.pod.entrypoint import Envelope, PodPaths, WorkerResult, run_job
from feature_pipeline.pod.network_probe import ProbeReport
from tests.fake_images import png_bytes

RECIPIENT = "age1" + "q" * 58
RUN_IDENTITY = "# public key: age1plain\nAGE-SECRET-KEY-1RUNIDENTITYSECRET\n"
HF_TOKEN = "hf_ORCHESTRATORTOKEN0000000"


@contextmanager
def plain_encrypt(recipient, out_path):
    with out_path.open("wb") as f:
        yield f


@contextmanager
def plain_decrypt(identity_path, archive):
    with archive.open("rb") as f:
        yield f


def safetensors_bytes(payload: bytes = b"\x01" * 16) -> bytes:
    """A minimal, complete safetensors file: one uint8 tensor holding `payload`."""
    header = json.dumps({"w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}).encode()
    return struct.pack("<Q", len(header)) + header + payload


def make_config(tmp: Path, stop_after: str = "full", **runpod) -> RemoteRunConfig:
    data = tmp / "data"
    data.mkdir(exist_ok=True)
    (data / "a.png").write_bytes(png_bytes(metadata=b"SECRET-GPS"))
    (data / "a.txt").write_text("SECRET CAPTION")
    out = tmp / "out"
    out.mkdir(exist_ok=True)
    ident = tmp / "age.key"
    ident.write_text("AGE-SECRET-KEY-1USERKEY\n")
    ident.chmod(0o600)
    return RemoteRunConfig.model_validate({
        "run": {"name": "t-001", "stop_after": stop_after},
        "dataset": {"path": str(data)},
        "output": {"dir": str(out)},
        "crypto": {"age_identity": str(ident), "age_recipient": RECIPIENT},
        "runpod": {"max_price_per_hour": 1.0, "image": "reg/x:1.0.0", "max_runtime_hours": 1, **runpod},
        "ssh": {"private_key": str(tmp / "ssh.key")},
        "safety": {"audit_log": str(tmp / "audit.jsonl")},
        "training": {"total_steps": 50, "low_vram_12gb": False, "activation_offload": False},
    })


class FakeRunpod:
    def __init__(self, terminate_fails=False, never_ready=False):
        self.pods: dict[str, Pod] = {}
        self.specs: list[PodSpec] = []
        self.terminated: list[str] = []
        self.terminate_fails = terminate_fails
        self.never_ready = never_ready
        self._n = 0

    def create_pod(self, spec):
        self._n += 1
        pod = Pod(f"pod{self._n}", spec.name, "creating" if self.never_ready else "running", "10.0.0.1", 22, spec.gpu, 1.0)
        self.pods[pod.id] = pod
        self.specs.append(spec)
        return pod

    def get_pod(self, pod_id):
        return self.pods.get(pod_id)

    def list_pods(self):
        return list(self.pods.values())

    def terminate_pod(self, pod_id):
        self.terminated.append(pod_id)
        if not self.terminate_fails:
            self.pods.pop(pod_id, None)

    def add_foreign(self, name="someone-elses-pod"):
        self.pods["foreign"] = Pod("foreign", name, "running")


class FakeSession:
    """Stands in for SSH to one pod; `run` of the entrypoint executes the real run_job."""

    def __init__(self, root: Path, behavior: "Behavior", attempt: int):
        self.root, self.b, self.attempt = root, behavior, attempt
        self.paths = PodPaths(root / "workspace", root / "shm")
        self.commands: list[str] = []
        self.stdin_seen: list[str] = []

    def _remote(self, remote: str) -> Path:
        mapping = {"/workspace/in/dataset.age": self.paths.archive, "/tmp/xfti.tar": self.root / "xfti.tar",
                   "/workspace/sealed/result.age": self.paths.sealed / "result.age"}
        if remote.startswith("/workspace/sealed/ckpt-") or remote == "/workspace/sealed/resume.age":
            return self.paths.sealed / remote.rsplit("/", 1)[1]
        if remote == "/workspace/in/resume.age":
            return self.paths.resume
        return mapping[remote]

    def host_fingerprint(self):
        return "SHA256:fake"

    def upload(self, local, remote):
        if self.b.upload_error:
            raise OSError("connection reset")
        dest = self._remote(remote)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, dest)
        if self.b.tamper_resume_upload and remote.endswith("resume.age"):
            data = bytearray(dest.read_bytes())
            data[len(data) // 2] ^= 0xFF
            dest.write_bytes(bytes(data))

    def download(self, remote, local):
        self.b.downloads += 1
        if self.b.download_fails_for >= self.b.downloads:
            raise OSError("download interrupted")
        src = self._remote(remote)
        shutil.copy(src, local)
        if self.b.corrupt_download:
            data = bytearray(local.read_bytes())
            data[len(data) // 2] ^= 0xFF
            local.write_bytes(bytes(data))

    def close(self):
        pass

    def run(self, command, *, stdin_text=None, on_line=None):
        self.commands.append(command)
        emit = on_line or (lambda _l: None)
        if "sha256sum" in command:
            digest = sha256_file(self.root / "xfti.tar")
            emit(f"{'0' * 64 if self.b.bundle_mismatch else digest}  /tmp/xfti.tar")
            return 0
        if "bootstrap.sh" in command:
            return self.b.bootstrap_exit
        if "feature_pipeline.pod.entrypoint" in command:
            return self._entrypoint(stdin_text or "", emit)
        if command.startswith("rm -rf "):
            return self._cleanup(shlex.split(command)[2:])
        return 0

    def _cleanup(self, targets):
        """Runs the real cleanup command against this fake pod's folders."""
        if self.b.cleanup_exit:
            return self.b.cleanup_exit
        for target in targets:
            if target == "/tmp/xfti.tar":
                local = self.root / "xfti.tar"
            elif target == "/dev/shm/xfti":
                local = self.paths.shm
            elif target.startswith("/workspace/"):
                local = self.paths.workdir / target.removeprefix("/workspace/")
            else:
                raise AssertionError(f"cleanup reached outside the run's folders: {target}")
            if local.is_dir():
                shutil.rmtree(local)
            else:
                local.unlink(missing_ok=True)
        return 0

    def _entrypoint(self, stdin_text, emit):
        self.stdin_seen.append(stdin_text)
        data = json.loads(stdin_text)
        env = Envelope(data["identity"], data["hf_token"], data["job"])
        code_override = self.b.exit_codes.get(self.attempt)
        if code_override is not None:
            emit(json.dumps({"event": "probe", "mbps": 40.0}))
            emit(json.dumps({"event": "failed", "reason": "simulated"}))
            return code_override

        def runner(script, settings, env_name, run_dir, log_path, seconds_left):
            out = Path(settings.get("output_dir", log_path.parent))
            log_path.write_text("log")
            if script.name.startswith("train"):
                self.b.seen_at_train = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
                for name, payload in self.b.resume_files.items():
                    (out / name).parent.mkdir(parents=True, exist_ok=True)
                    (out / name).write_bytes(payload)
                for name, payload in self.b.checkpoints:
                    (out / name).write_bytes(safetensors_bytes(payload))
                (out / "lora_final.safetensors").write_bytes(b"LORA-WEIGHTS" * 100)
            return WorkerResult(self.b.train_exit if script.name.startswith("train") else 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = run_job(env, self.paths, Path("/w"), downloader=lambda *a: None, runner=runner,
                           encryptor=plain_encrypt, decryptor=plain_decrypt,
                           prober=lambda *a: ProbeReport(900.0, 10**11, 100.0, False, True),
                           env_gatherer=lambda p: {"torch": "x", "cuda_available": True, "capability": "120",
                                                   "arch_list": ["sm_120"], "bnb_nf4": "ok", "shm_free_gb": 9.0,
                                                   "disk_free_gb": 200.0, "ram_gb": 128.0})
        for line in buf.getvalue().splitlines():
            emit(line)
        return code


class Behavior:
    def __init__(self, **kw):
        self.exit_codes: dict[int, int] = {}
        self.train_exit = 0
        self.resume_files: dict[str, bytes] = {}  # what the fake trainer leaves for a later resume
        self.seen_at_train: list[str] | None = None  # the output folder as the trainer found it
        self.tamper_resume_upload = False
        self.checkpoints: list[tuple[str, bytes]] = []  # (name, payload) the fake trainer exports
        self.bootstrap_exit = 0
        self.bundle_mismatch = False
        self.upload_error = False
        self.download_fails_for = 0  # fail the first N download calls
        self.cleanup_exit = 0
        self.corrupt_download = False
        self.downloads = 0
        self.__dict__.update(kw)


class FakeSessions:
    def __init__(self, root: Path, behavior: Behavior):
        self.root, self.b = root, behavior
        self.sessions: list[FakeSession] = []

    def open(self, pod):
        s = FakeSession(self.root / pod.id, self.b, len(self.sessions) + 1)
        self.sessions.append(s)
        return s


def make_deps(tmp: Path, client: FakeRunpod, behavior: Behavior | None = None, **kw) -> tuple[Deps, FakeSessions]:
    sessions = FakeSessions(tmp / "pods", behavior or Behavior())
    ticks = [0.0]

    def clock():
        ticks[0] += 1.0
        return ticks[0]

    deps = Deps(
        client=client, sessions=sessions, env={"HF_TOKEN": HF_TOKEN, "RUNPOD_API_KEY": "k"},
        encryptor=plain_encrypt, decryptor=plain_decrypt,
        keygen=lambda: EphemeralKey("age1plain", RUN_IDENTITY),
        bundle_builder=lambda dest: _bundle(dest), clock=clock, sleep=lambda s: None,
        ready_timeout_seconds=5.0, poll_seconds=0.0, download_attempts=2, watchdog_poll_seconds=0.05, **kw,
    )
    return deps, sessions


def _bundle(dest: Path) -> Bundle:
    dest.write_bytes(b"BUNDLE-BYTES")
    return Bundle(dest, sha256_file(dest), ["x"], 12)

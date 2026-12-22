"""The whole data path on this machine, no pod: package -> entrypoint -> seal -> receive.

Runs twice: with a pass-through cipher (always, so the logic is checked everywhere) and with
the real `age` binary (skipped when it is not installed). Workers and downloads are fakes, so
no GPU, model or network is used.
"""

import shutil
from contextlib import contextmanager
from pathlib import Path

import pytest

from feature_pipeline.infrastructure.remote_output import SealedOutput, receive_output
from feature_pipeline.infrastructure.remote_package import (
    age_decrypt,
    age_encrypt,
    generate_ephemeral_key,
    package_dataset,
)
from feature_pipeline.pod.entrypoint import Envelope, PodPaths, WorkerResult, run_job
from tests.fake_images import png_bytes

HF_TOKEN = "hf_LOOPBACKTOKEN000000000000"


@contextmanager
def _plain_encrypt(recipient, out_path):
    with out_path.open("wb") as f:
        yield f


@contextmanager
def _plain_decrypt(identity_path, archive):
    with archive.open("rb") as f:
        yield f


class Cipher:
    def __init__(self, real: bool):
        self.real = real
        self.encrypt = age_encrypt if real else _plain_encrypt
        self.decrypt = age_decrypt if real else _plain_decrypt

    def keypair(self, tmp: Path, name: str) -> tuple[str, str, Path]:
        """(recipient, identity text, identity file)"""
        if self.real:
            key = generate_ephemeral_key()
            recipient, identity = key.recipient, key.identity
        else:
            recipient, identity = "age1plain", "# public key: age1plain\nAGE-SECRET-KEY-1PLAIN\n"
        path = tmp / f"{name}.txt"
        path.write_text(identity)
        path.chmod(0o600)
        return recipient, identity, path


@pytest.fixture(params=["plain", pytest.param("age", marks=pytest.mark.skipif(
    not (shutil.which("age") and shutil.which("age-keygen")), reason="age not installed"))])
def cipher(request):
    return Cipher(real=request.param == "age")


def _fake_runner(script, settings, env_name, run_dir, log_path, seconds_left):
    out = Path(settings.get("output_dir", log_path.parent))
    log_path.write_text(f"{script.name} ok")
    if script.name.startswith("train"):
        (out / "lora_final.safetensors").write_bytes(b"LORA-WEIGHTS" * 1000)
        (out / "train_log.csv").write_text("step,loss\n1,0.1\n")
        (out / "preview_1.png").write_bytes(b"RECONSTRUCTION-OF-TRAINING-DATA")
    return WorkerResult(0)


def test_dataset_goes_up_and_the_lora_comes_back_and_nothing_else(tmp_path, cipher, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(png_bytes(metadata=b"SECRET-GPS-A"))
    (data / "a.txt").write_text("SECRET CAPTION A")

    run_recipient, run_identity, _ = cipher.keypair(tmp_path, "run")
    user_recipient, _, user_identity = cipher.keypair(tmp_path, "user")

    paths = PodPaths(tmp_path / "work", tmp_path / "shm")
    (paths.workdir / "in").mkdir(parents=True)
    pkg = package_dataset(data, [], run_recipient, paths.archive, encryptor=cipher.encrypt)
    if cipher.real:
        raw = paths.archive.read_bytes()
        assert b"SECRET" not in raw and b"PIXELS" not in raw

    job = {"run_name": "loop", "recipient": user_recipient, "dataset_digest": pkg.manifest_digest,
           "max_runtime_hours": 1, "hf_repos": {"base": "o/b", "nf4": "o/n"}, "precache": {}, "train": {}}
    env = Envelope(run_identity, HF_TOKEN, job)
    code = run_job(env, paths, Path("/w"), downloader=lambda *a: None, runner=_fake_runner,
                   encryptor=cipher.encrypt, decryptor=cipher.decrypt)
    assert code == 0

    # The pod left nothing readable behind.
    assert not paths.identity.exists() and not paths.dataset.exists() and not paths.cache.exists()
    printed = capsys.readouterr().out
    assert "SECRET" not in printed and HF_TOKEN not in printed

    # Locally, with the user's key: verified, decrypted, and only weights and logs.
    report = SealedOutput.from_json((paths.sealed / "report.json").read_text())
    sealed = paths.sealed / "result.age"
    if cipher.real:
        assert b"LORA-WEIGHTS" not in sealed.read_bytes()
    got = receive_output(sealed, report, user_identity, tmp_path / "local" / "loop", decryptor=cipher.decrypt)
    assert (got.directory / "lora_final.safetensors").read_bytes() == b"LORA-WEIGHTS" * 1000
    assert "preview_1.png" not in got.files


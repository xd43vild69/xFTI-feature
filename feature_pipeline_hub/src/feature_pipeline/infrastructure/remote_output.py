"""The way back: the trained LoRA is sealed on the pod and opened only on this machine.

On the pod, `seal_outputs` encrypts to the user's PUBLIC key, so nothing there can open
what it produced. Here, `receive_output` refuses to decrypt until the downloaded file's
size and hash match what the pod reported, then opens it into a staging folder and moves
the result into place only if every file in it matches its manifest. The pod is destroyed
only after this returns: a LoRA that cannot be opened is not a result.

What is sealed is a whitelist of the trainer's top-level files. Previews, optimizer state
and anything else in the folder (previews are reconstructions of the training data) stay
behind on the pod and die with it.
"""

from __future__ import annotations

import json
import shutil
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from feature_pipeline.infrastructure.remote_package import (
    Decryptor,
    Encryptor,
    PackageError,
    age_decrypt,
    age_encrypt,
    extract_archive,
    manifest_digest,
    sha256_file,
    write_archive,
)

RESULT_SUFFIXES = {".safetensors"}
RESUME_DIR = "resume_checkpoint"
RESUME_FILES = ("current_step.txt", "optimizer.pt")
LOG_SUFFIXES = {".csv", ".log", ".txt"}


def select_output_files(output_dir: Path, *, latest_only: bool = False) -> list[Path]:
    """Top-level LoRA weights and logs of a run; with `latest_only`, just the newest weights."""
    top = [p for p in output_dir.iterdir() if p.is_file() and not p.is_symlink()]
    weights = sorted((p for p in top if p.suffix.lower() in RESULT_SUFFIXES), key=lambda p: p.stat().st_mtime)
    if latest_only:
        weights = weights[-1:]
    logs = [p for p in top if p.suffix.lower() in LOG_SUFFIXES]
    return sorted(weights + logs)


MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024


def weights_complete(path: Path) -> bool:
    """True when `path` is a whole safetensors file, not one the trainer is still writing.

    The header lists where each tensor ends, so a complete file is exactly 8 + header + the
    largest end offset bytes long; a file caught mid-write is shorter.
    """
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            prefix = f.read(8)
            if len(prefix) < 8:
                return False
            (header_len,) = struct.unpack("<Q", prefix)
            if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER or header_len > size - 8:
                return False
            header = json.loads(f.read(header_len))
    except (OSError, ValueError):
        return False
    if not isinstance(header, dict):
        return False
    end = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(x, int) for x in offsets)):
            return False
        end = max(end, offsets[1])
    return bool(size == 8 + header_len + end)


@dataclass(frozen=True)
class SealedOutput:
    """What the pod reports about the encrypted file, to be checked after download."""

    file: str
    size: int
    sha256: str
    manifest_digest: str
    file_count: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> SealedOutput:
        try:
            return cls(**json.loads(text))
        except (ValueError, TypeError) as e:
            raise PackageError("the pod's seal report is not readable") from e


def seal_outputs(
    output_dir: Path,
    recipient: str,
    dest: Path,
    *,
    latest_only: bool = False,
    require_weights: bool = True,
    encryptor: Encryptor = age_encrypt,
) -> SealedOutput:
    """Runs on the pod: encrypt the run's result to `recipient` (the user's public key)."""
    files = select_output_files(output_dir, latest_only=latest_only)
    if not files:
        raise PackageError("the run left nothing to seal")
    if require_weights and not any(p.suffix.lower() in RESULT_SUFFIXES for p in files):
        raise PackageError("the run produced no LoRA weights to seal")
    digest, _ = write_archive(output_dir, files, recipient, dest, encryptor=encryptor)
    return SealedOutput(dest.name, dest.stat().st_size, sha256_file(dest), digest, len(files))


def resume_state_files(output_dir: Path) -> list[Path]:
    """What a later run needs to continue this one, or [] when the trainer left no complete state.

    The trainer writes the adapter, then the optimizer, then `current_step.txt` last, so a state
    without the step marker or the adapter is a save that did not finish and is not offered.
    """
    adapter = output_dir / RESUME_DIR
    top = [output_dir / n for n in RESUME_FILES]
    if not (adapter / "adapter_model.safetensors").is_file() or not (output_dir / "current_step.txt").is_file():
        return []
    inside = [p for p in adapter.iterdir() if p.is_file() and not p.is_symlink()]
    return sorted([p for p in top if p.is_file() and not p.is_symlink()] + inside)


def seal_resume_state(output_dir: Path, recipient: str, dest: Path, *,
                      encryptor: Encryptor = age_encrypt) -> SealedOutput | None:
    files = resume_state_files(output_dir)
    if not files:
        return None
    digest, _ = write_archive(output_dir, files, recipient, dest, encryptor=encryptor)
    return SealedOutput(dest.name, dest.stat().st_size, sha256_file(dest), digest, len(files))


def seal_weights(
    output_dir: Path,
    weights: Path,
    recipient: str,
    dest: Path,
    *,
    encryptor: Encryptor = age_encrypt,
) -> SealedOutput:
    """Runs on the pod while training: seal ONE finished checkpoint, so it can be fetched early."""
    digest, _ = write_archive(output_dir, [weights], recipient, dest, encryptor=encryptor)
    return SealedOutput(dest.name, dest.stat().st_size, sha256_file(dest), digest, 1)


@dataclass(frozen=True)
class ReceivedOutput:
    directory: Path
    files: dict[str, str]  # name -> sha256 of the decrypted file, for the audit record
    manifest_digest: str


def receive_output(
    downloaded: Path,
    report: SealedOutput,
    identity_path: Path,
    dest_dir: Path,
    *,
    decryptor: Decryptor = age_decrypt,
) -> ReceivedOutput:
    """Verify, decrypt and place the downloaded result. Raises PackageError on any mismatch.

    `dest_dir` must not hold anything yet, and is left untouched when this fails.
    """
    if not downloaded.is_file():
        raise PackageError("the downloaded file is missing")
    if downloaded.stat().st_size != report.size:
        raise PackageError(
            f"size mismatch: downloaded {downloaded.stat().st_size} bytes, the pod sealed {report.size}"
        )
    if sha256_file(downloaded) != report.sha256:
        raise PackageError("hash mismatch: the download is not what the pod sealed")
    if dest_dir.exists() and any(dest_dir.iterdir()):
        raise PackageError(f"{dest_dir} is not empty; refusing to mix runs")

    staging = dest_dir.with_name(dest_dir.name + ".incoming")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        manifest = extract_archive(downloaded, identity_path, staging, decryptor=decryptor)
        digest = manifest_digest(manifest)
        if digest != report.manifest_digest:
            raise PackageError("the opened archive is not the one the pod described")
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            dest_dir.rmdir()
        staging.rename(dest_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    entries = cast("list[dict[str, Any]]", manifest["files"])
    files = {str(e["path"]): str(e["sha256"]) for e in entries}
    return ReceivedOutput(dest_dir, files, digest)

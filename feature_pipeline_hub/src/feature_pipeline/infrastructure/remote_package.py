"""Packaging of a dataset for a remote run: select, hash, archive and encrypt, then the reverse.

What leaves the machine is decided here, by a whitelist: images and their captions, and
nothing else, so a stray notes file or export never travels. The archive is streamed
straight into the encryptor, so the plaintext is never written to disk locally. The key
is a fresh age identity per run (`generate_ephemeral_key`), not the long-lived one: the
pod needs a key to decrypt, and the one that decrypts the LoRA must never go there.

`extract_archive` is the inverse and has no dependency on the rest of the hub, so the
pod-side entrypoint can ship it alone. It refuses anything that could write outside its
destination and checks every file against the manifest before reporting success.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
CAPTION_SUFFIX = ".txt"
MANIFEST_NAME = "MANIFEST.json"
MANIFEST_VERSION = 1
_CHUNK = 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024  # a manifest lists names and hashes; anything bigger is not one

Encryptor = Callable[[str, Path], AbstractContextManager[IO[bytes]]]
Decryptor = Callable[[Path, Path], AbstractContextManager[IO[bytes]]]


class PackageError(Exception):
    """Packaging or unpacking failed; the message never contains dataset content."""


# ── Selection ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DatasetFiles:
    images: list[Path]
    captions: list[Path]
    # Present in the folder but never packaged: symlinks (they can point outside it).
    skipped_links: list[Path] = field(default_factory=list)


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def list_dataset_files(root: Path, exclude: list[str]) -> DatasetFiles:
    """Images and captions under `root`, minus exclusions and symlinks."""
    excluded = [root / e for e in exclude]
    images: list[Path] = []
    captions: list[Path] = []
    links: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for d in list(dirnames):
            if (base / d).is_symlink():
                links.append(base / d)
                dirnames.remove(d)
        for name in filenames:
            p = base / name
            if p.is_symlink():
                links.append(p)
            elif any(p == x or _inside(p, x) for x in excluded):
                continue
            elif p.suffix.lower() in IMAGE_SUFFIXES:
                images.append(p)
            elif p.suffix.lower() == CAPTION_SUFFIX:
                captions.append(p)
    return DatasetFiles(sorted(images), sorted(captions), sorted(links))


# ── Manifest ─────────────────────────────────────────────────────────────────


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: Path, files: list[Path]) -> dict[str, object]:
    entries = [
        {"path": p.relative_to(root).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)}
        for p in sorted(files)
    ]
    return {"version": MANIFEST_VERSION, "files": entries}


def manifest_digest(manifest: dict[str, object]) -> str:
    """Stable hash of a manifest, for the audit log and for the pod to confirm what it got."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# ── age ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EphemeralKey:
    """A per-run age key. The identity is a secret and stays out of repr and logs."""

    recipient: str
    identity: str = field(repr=False)


def run_keygen(run: Callable[..., "subprocess.CompletedProcess[str]"], *extra: str) -> "subprocess.CompletedProcess[str]":
    """Run `age-keygen` asking for a CLASSIC X25519 key, whatever version of age this is.

    age 1.4 generates post-quantum keys by default (`age1pq1...`) and needs `-pq=false` for a classic
    one. The pod runs the age of Ubuntu 24.04 (1.1.1), which cannot use a post-quantum key at all, so
    both the dataset's key and the user's must be classic. Older versions do not know the flag and
    already make classic keys: they are asked again without it.
    """
    done = run(["age-keygen", "-pq=false", *extra], capture_output=True, text=True, check=False)
    if done.returncode != 0 and "not defined" in (done.stderr or ""):
        done = run(["age-keygen", *extra], capture_output=True, text=True, check=False)
    return done


def generate_ephemeral_key(run: Callable[..., "subprocess.CompletedProcess[str]"] = subprocess.run) -> EphemeralKey:
    done = run_keygen(run)
    if done.returncode != 0:
        raise PackageError("age-keygen failed; is age installed?")
    recipient = ""
    for line in done.stdout.splitlines():
        if line.lower().startswith("# public key:"):
            recipient = line.split(":", 1)[1].strip()
    if not recipient or "AGE-SECRET-KEY-" not in done.stdout:
        raise PackageError("age-keygen produced no usable key")
    if recipient.startswith("age1pq1"):
        raise PackageError("age-keygen made a post-quantum key, which the pod's age cannot use")
    return EphemeralKey(recipient=recipient, identity=done.stdout)


@contextmanager
def age_encrypt(recipient: str, out_path: Path) -> Iterator[IO[bytes]]:
    """A writable stream whose bytes land encrypted in `out_path`."""
    try:
        proc = subprocess.Popen(
            ["age", "-r", recipient, "-o", str(out_path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as e:
        raise PackageError("could not run age; is it installed?") from e
    assert proc.stdin is not None and proc.stderr is not None
    try:
        yield proc.stdin
    finally:
        proc.stdin.close()
        proc.wait()
        proc.stderr.close()
    if proc.returncode != 0:
        out_path.unlink(missing_ok=True)
        raise PackageError(f"age failed to encrypt (exit {proc.returncode})")
    out_path.chmod(0o600)


@contextmanager
def age_decrypt(identity_path: Path, archive: Path) -> Iterator[IO[bytes]]:
    """A readable stream of the decrypted bytes of `archive`."""
    try:
        proc = subprocess.Popen(
            ["age", "-d", "-i", str(identity_path), str(archive)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except OSError as e:
        raise PackageError("could not run age; is it installed?") from e
    assert proc.stdout is not None
    try:
        yield proc.stdout
    finally:
        proc.stdout.close()
        proc.wait()
    if proc.returncode != 0:
        raise PackageError("age could not decrypt the archive (wrong key or corrupt file)")


# ── Package ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PackageResult:
    archive: Path
    manifest_digest: str
    file_count: int
    total_bytes: int
    skipped_links: int


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    # Normalized so the archive carries no owner, timestamp or permission of this machine.
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.mode = 0o600
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def package_dataset(
    root: Path,
    exclude: list[str],
    recipient: str,
    dest: Path,
    *,
    encryptor: Encryptor = age_encrypt,
) -> PackageResult:
    """Encrypt the dataset's images and captions into `dest`. Plaintext never touches disk."""
    selected = list_dataset_files(root, exclude)
    if not selected.images:
        raise PackageError("no images to package")
    image_stems = {p.with_suffix("") for p in selected.images}
    caption_set = set(selected.captions)
    missing = [p.name for p in selected.images if p.with_suffix(CAPTION_SUFFIX) not in caption_set]
    if missing:
        raise PackageError(f"{len(missing)} image(s) without a caption")
    # A caption whose image is excluded must not travel alone.
    captions = [c for c in selected.captions if c.with_suffix("") in image_stems]
    files = selected.images + captions

    digest, total = write_archive(root, files, recipient, dest, encryptor=encryptor)
    return PackageResult(dest, digest, len(files), total, len(selected.skipped_links))


def write_archive(
    root: Path,
    files: list[Path],
    recipient: str,
    dest: Path,
    *,
    encryptor: Encryptor = age_encrypt,
) -> tuple[str, int]:
    """Encrypt `files` (paths under `root`) into `dest`. Returns (manifest digest, total bytes).

    Shared by both directions: the dataset going up and the LoRA coming down.
    """
    manifest = build_manifest(root, files)
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")

    with encryptor(recipient, dest) as sink, tarfile.open(fileobj=sink, mode="w|") as tar:
        tar.addfile(_tarinfo(MANIFEST_NAME, len(manifest_bytes)), io.BytesIO(manifest_bytes))
        for p in sorted(files):
            with p.open("rb") as f:
                tar.addfile(_tarinfo(p.relative_to(root).as_posix(), p.stat().st_size), f)
    return manifest_digest(manifest), sum(p.stat().st_size for p in files)


# ── Unpack (also runs on the pod) ────────────────────────────────────────────


def _safe_relative(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise PackageError("archive contains an unsafe path")
    return p


def extract_archive(
    archive: Path,
    identity_path: Path,
    dest: Path,
    *,
    decryptor: Decryptor = age_decrypt,
) -> dict[str, object]:
    """Decrypt into `dest`, verifying every file against the manifest. Returns the manifest."""
    dest.mkdir(parents=True, exist_ok=True)
    expected: dict[str, dict[str, object]] = {}
    manifest: dict[str, object] | None = None
    seen: set[str] = set()

    with decryptor(identity_path, archive) as source, tarfile.open(fileobj=source, mode="r|") as tar:
        for member in tar:
            if not member.isreg():
                raise PackageError("archive contains something that is not a regular file")
            stream = tar.extractfile(member)
            if stream is None:
                raise PackageError("unreadable archive member")
            if manifest is None:
                if member.name != MANIFEST_NAME:
                    raise PackageError("archive does not start with its manifest")
                if member.size > MAX_MANIFEST_BYTES:
                    raise PackageError("the manifest is implausibly large")
                manifest = json.loads(stream.read())
                if not isinstance(manifest, dict) or manifest.get("version") != MANIFEST_VERSION:
                    raise PackageError("unsupported manifest version")
                expected = {str(e["path"]): e for e in manifest["files"]}  # type: ignore[attr-defined]
                continue

            rel = _safe_relative(member.name)
            entry = expected.get(rel.as_posix())
            if entry is None or rel.as_posix() in seen:
                raise PackageError("archive contains a file the manifest does not list")
            if member.size != entry["size"]:
                # Checked before writing: the archive may come from a pod we do not control.
                raise PackageError("a file's size does not match its manifest entry")
            target = dest.joinpath(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with target.open("wb") as out:
                while chunk := stream.read(_CHUNK):
                    h.update(chunk)
                    out.write(chunk)
            target.chmod(0o600)
            if h.hexdigest() != entry["sha256"] or target.stat().st_size != entry["size"]:
                raise PackageError("a file does not match its manifest hash")
            seen.add(rel.as_posix())

    if manifest is None:
        raise PackageError("archive is empty")
    if seen != set(expected):
        raise PackageError("archive is missing files listed in the manifest")
    return manifest

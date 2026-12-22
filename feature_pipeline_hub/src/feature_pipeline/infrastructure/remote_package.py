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
from typing import IO, Any

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
CAPTION_SUFFIX = ".txt"
MANIFEST_NAME = "MANIFEST.json"
# Krea 2's per-image loss weights, read by the trainer from the dataset root (krea2.curation).
# They name images by stem, so they travel rewritten to the opaque names; nothing else in them does.
CURATION_REPORT = "curation_report.json"
CURATION_OVERRIDES = "curation_overrides.json"
CURATION_FILES = (CURATION_REPORT, CURATION_OVERRIDES)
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
    # Name in the archive -> path relative to the dataset root. Stays on this machine: it is the
    # only link between the opaque names the pod sees and the files they came from.
    names: dict[str, str] = field(default_factory=dict)
    # Images whose bytes changed because metadata was removed from them.
    scrubbed_images: int = 0


# ── Metadata removal ─────────────────────────────────────────────────────────
#
# A phone photo carries GPS coordinates, the capture time, the camera's serial number and often a
# thumbnail, none of which the trainer reads. They are removed from the bytes without decoding the
# pixels, so nothing is re-encoded and the image the trainer sees is the same one. Each format is
# filtered by a whitelist of what decoding needs: anything not on it (including whatever a future
# camera invents) does not travel. The LTX workers open images with `Image.open(...).convert("RGB")`
# and never apply the EXIF orientation, so dropping that tag changes nothing they compute.


def _scrub_jpeg(data: bytes) -> bytes:
    # Kept: APP0 (JFIF), APP2 only when it is an ICC profile, APP14 (Adobe: tells the decoder the
    # colour transform). Dropped: APP1 (EXIF, XMP, embedded thumbnail), APP2 MPF (iPhone depth and
    # gain maps), APP13 (IPTC), comments, every other APPn, and anything after the end marker.
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    out = bytearray(b"\xff\xd8")
    i, n = 2, len(data)
    while i < n:
        if data[i] != 0xFF:
            raise ValueError("expected a marker")
        while i < n and data[i] == 0xFF:  # fill bytes
            i += 1
        if i >= n:
            raise ValueError("truncated")
        marker = data[i]
        i += 1
        if marker == 0xD9:  # EOI: the image ends here, whatever is appended after it
            out += b"\xff\xd9"
            return bytes(out)
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:  # standalone markers
            out += bytes((0xFF, marker))
            continue
        if i + 2 > n:
            raise ValueError("truncated")
        length = int.from_bytes(data[i:i + 2], "big")
        if length < 2 or i + length > n:
            raise ValueError("bad segment length")
        segment = data[i - 2:i + length]
        payload = data[i + 2:i + length]
        i += length
        keep = (marker == 0xE0 or marker == 0xEE or (marker == 0xE2 and payload.startswith(b"ICC_PROFILE\x00"))
                or not (0xE0 <= marker <= 0xEF or marker == 0xFE))
        if keep:
            out += segment
        if marker == 0xDA:  # start of scan: copy the entropy-coded data up to the next real marker
            start = i
            while i < n - 1:
                if data[i] == 0xFF and data[i + 1] != 0x00 and not 0xD0 <= data[i + 1] <= 0xD7:
                    break
                i += 1
            else:
                raise ValueError("scan never ends")
            out += data[start:i]
    raise ValueError("no end marker")


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Critical chunks, colour and transparency, physical size, and APNG frames. Not tEXt, zTXt, iTXt,
# eXIf or tIME, nor any private chunk.
_PNG_KEEP = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT",
             b"bKGD", b"pHYs", b"cICP", b"acTL", b"fcTL", b"fdAT"}


def _scrub_png(data: bytes) -> bytes:
    if not data.startswith(_PNG_SIGNATURE):
        raise ValueError("not a PNG")
    out = bytearray(_PNG_SIGNATURE)
    i, n = len(_PNG_SIGNATURE), len(data)
    while i + 12 <= n:
        length = int.from_bytes(data[i:i + 4], "big")
        kind = data[i + 4:i + 8]
        end = i + 12 + length
        if end > n:
            raise ValueError("truncated chunk")
        if kind in _PNG_KEEP:
            out += data[i:end]
        i = end
        if kind == b"IEND":
            return bytes(out)
    raise ValueError("no IEND chunk")


# Image data, alpha, animation and colour profile. Not EXIF or XMP, nor anything unknown.
_WEBP_KEEP = {b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP"}
_VP8X_EXIF, _VP8X_XMP = 0x08, 0x04


def _scrub_webp(data: bytes) -> bytes:
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError("not a WebP")
    end = min(len(data), 8 + int.from_bytes(data[4:8], "little"))
    body = bytearray(b"WEBP")
    i = 12
    while i + 8 <= end:
        kind = data[i:i + 4]
        size = int.from_bytes(data[i + 4:i + 8], "little")
        stop = i + 8 + size + (size & 1)
        if i + 8 + size > end:
            raise ValueError("truncated chunk")
        if kind in _WEBP_KEEP:
            chunk = bytearray(data[i:min(stop, end)])
            if kind == b"VP8X" and size >= 1:
                chunk[8] &= ~(_VP8X_EXIF | _VP8X_XMP) & 0xFF
            if len(chunk) < 8 + size + (size & 1):
                chunk += b"\x00"
            body += chunk
        i = stop
    if len(body) == 4:
        raise ValueError("no image data")
    return b"RIFF" + len(body).to_bytes(4, "little") + bytes(body)


_SCRUBBERS: dict[str, Callable[[bytes], bytes]] = {
    ".jpg": _scrub_jpeg, ".jpeg": _scrub_jpeg, ".png": _scrub_png, ".webp": _scrub_webp,
}


def scrub_image(data: bytes, suffix: str) -> bytes:
    """`data` with every metadata block removed and the pixels untouched.

    An image that cannot be parsed is refused rather than sent as it is: sending it would send
    whatever metadata it carries.
    """
    scrubber = _SCRUBBERS.get(suffix.lower())
    if scrubber is None:
        raise PackageError(f"no metadata filter for {suffix} images")
    try:
        return scrubber(data)
    except (ValueError, IndexError):
        raise PackageError(f"a {suffix} image could not be parsed to remove its metadata; "
                           "re-save it, or exclude it") from None


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    # Normalized so the archive carries no owner, timestamp or permission of this machine.
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.mode = 0o600
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def rename_curation_report(report: dict[str, Any], stems: dict[str, str], files: dict[str, str]) -> dict[str, Any]:
    """`report` with every image named by its opaque name, and only the keys the trainer reads.

    `stems` maps an original stem to its opaque stem, `files` an original file name to its opaque
    file name. An image that does not travel (excluded, or no longer in the folder) is dropped: the
    trainer only looks up the images it has in its cache. Scores and weights are numbers; the
    scanner's other fields (paths, notes) stay here.
    """
    images: dict[str, Any] = {}
    for stem, entry in (report.get("images") or {}).items():
        if stem in stems and isinstance(entry, dict):
            kept: dict[str, Any] = {"file": files.get(str(entry.get("file", "")), stems[stem])}
            if isinstance(entry.get("score"), (int, float)):
                kept["score"] = entry["score"]
            images[stems[stem]] = kept
    out: dict[str, Any] = {"images": images}
    for key in ("auto_threshold", "mode", "weights"):
        if key in report:
            out[key] = report[key]
    baselines = []
    for b in report.get("baselines") or []:
        if str(b) in files:
            baselines.append(files[str(b)])
        elif PurePosixPath(str(b)).stem in stems:
            baselines.append(stems[PurePosixPath(str(b)).stem])
    out["baselines"] = baselines
    return out


def rename_curation_overrides(overrides: dict[str, Any], stems: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(overrides.get("threshold"), (int, float)):
        out["threshold"] = overrides["threshold"]
    groups = overrides.get("groups") or {}
    out["groups"] = {stems[k]: v for k, v in groups.items() if k in stems and isinstance(v, str)}
    return out


def _curation_entries(root: Path, names: dict[str, str]) -> list[tuple[str, bytes]]:
    """The curation files at `root`, rewritten to the opaque names in `names` (archive -> original)."""
    stems: dict[str, str] = {}
    files: dict[str, str] = {}
    for opaque, original in names.items():
        if PurePosixPath(opaque).suffix.lower() in IMAGE_SUFFIXES:
            files[PurePosixPath(original).name] = PurePosixPath(opaque).name
            stems[PurePosixPath(original).stem] = PurePosixPath(opaque).stem
    out: list[tuple[str, bytes]] = []
    for name, rename in ((CURATION_REPORT, lambda d: rename_curation_report(d, stems, files)),
                         (CURATION_OVERRIDES, lambda d: rename_curation_overrides(d, stems))):
        path = root / name
        if not path.is_file() or path.is_symlink():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise PackageError(f"{name} cannot be read as JSON") from e
        if not isinstance(data, dict):
            raise PackageError(f"{name} is not a JSON object")
        out.append((name, json.dumps(rename(data), sort_keys=True).encode("utf-8")))
    return out


def package_dataset(
    root: Path,
    exclude: list[str],
    recipient: str,
    dest: Path,
    *,
    encryptor: Encryptor = age_encrypt,
    include_curation: bool = False,
) -> PackageResult:
    """Encrypt the dataset's images and captions into `dest`. Plaintext never touches disk.

    What travels is not the folder as it is: every image loses its metadata (`scrub_image`) and
    every file is renamed to an opaque number (`00001.jpg` + `00001.txt`), so neither a GPS tag nor
    a file called after the person reaches the pod, its logs or the result. A subfolder becomes an
    opaque folder too (`d001/`), so the trainer sees the same layout it would have seen. The
    returned `names` maps each opaque name back; it never leaves this machine.

    `include_curation` (Krea 2) adds the root's curation files, rewritten to the opaque names.
    """
    selected = list_dataset_files(root, exclude)
    if not selected.images:
        raise PackageError("no images to package")
    caption_set = set(selected.captions)
    missing = [p.name for p in selected.images if p.with_suffix(CAPTION_SUFFIX) not in caption_set]
    if missing:
        raise PackageError(f"{len(missing)} image(s) without a caption")
    # Captions travel only beside their image, so one whose image is excluded stays here.

    folders: dict[Path, str] = {}
    for p in selected.images:
        parent = p.parent.relative_to(root)
        if parent not in folders:
            folders[parent] = "" if parent == Path(".") else f"d{sum(1 for v in folders.values() if v) + 1:03d}/"
    entries: list[tuple[str, Path, bool]] = []  # (name in the archive, source, is an image)
    names: dict[str, str] = {}
    for i, image in enumerate(selected.images, start=1):
        stem = f"{folders[image.parent.relative_to(root)]}{i:05d}"
        caption = image.with_suffix(CAPTION_SUFFIX)
        for name, source, is_image in ((f"{stem}{image.suffix.lower()}", image, True),
                                       (f"{stem}{CAPTION_SUFFIX}", caption, False)):
            entries.append((name, source, is_image))
            names[name] = source.relative_to(root).as_posix()

    generated = dict(_curation_entries(root, names)) if include_curation else {}

    def read(source: Path, is_image: bool) -> bytes:
        data = source.read_bytes()
        return scrub_image(data, source.suffix) if is_image else data

    manifest_entries = []
    scrubbed = 0
    for name, source, is_image in entries:
        data = read(source, is_image)
        if is_image and len(data) != source.stat().st_size:
            scrubbed += 1
        manifest_entries.append({"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    for name, data in generated.items():
        manifest_entries.append({"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest_entries.sort(key=lambda e: str(e["path"]))
    manifest: dict[str, object] = {"version": MANIFEST_VERSION, "files": manifest_entries}
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    expected = {str(e["path"]): e["sha256"] for e in manifest_entries}

    total = 0
    with encryptor(recipient, dest) as sink, tarfile.open(fileobj=sink, mode="w|") as tar:
        tar.addfile(_tarinfo(MANIFEST_NAME, len(manifest_bytes)), io.BytesIO(manifest_bytes))
        for name, source, is_image in sorted(entries):
            data = read(source, is_image)  # read again rather than hold the whole dataset in memory
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise PackageError("a dataset file changed while it was being packaged; try again")
            tar.addfile(_tarinfo(name, len(data)), io.BytesIO(data))
            total += len(data)
        for name, data in sorted(generated.items()):
            tar.addfile(_tarinfo(name, len(data)), io.BytesIO(data))
            total += len(data)
    return PackageResult(dest, manifest_digest(manifest), len(entries) + len(generated), total, len(selected.skipped_links),
                         names=names, scrubbed_images=scrubbed)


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

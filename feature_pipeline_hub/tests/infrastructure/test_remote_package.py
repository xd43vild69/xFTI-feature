import io
import json
import shutil
import subprocess
import tarfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from feature_pipeline.infrastructure.remote_package import (
    MANIFEST_NAME,
    EphemeralKey,
    PackageError,
    extract_archive,
    generate_ephemeral_key,
    list_dataset_files,
    manifest_digest,
    package_dataset,
)


# A pass-through "cipher": the tests cover selection, manifest and safety, not age itself.
@contextmanager
def plain_encrypt(recipient, out_path):
    with out_path.open("wb") as f:
        yield f


@contextmanager
def plain_decrypt(identity_path, archive):
    with archive.open("rb") as f:
        yield f


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    (root / "sub").mkdir(parents=True)
    for name in ("a.png", "sub/b.jpg"):
        (root / name).write_bytes(b"PIXELDATA-" + name.encode())
        (root / name).with_suffix(".txt").write_text(f"caption of {name}")
    return root


def _pack(root, dest, exclude=()):
    return package_dataset(root, list(exclude), "age1x", dest, encryptor=plain_encrypt)


def _members(archive: Path) -> set[str]:
    with tarfile.open(archive) as t:
        return set(t.getnames())


def test_roundtrip_restores_every_file_byte_for_byte(tmp_path):
    root = _dataset(tmp_path)
    result = _pack(root, tmp_path / "ds.age")
    out = tmp_path / "pod"
    manifest = extract_archive(result.archive, tmp_path / "id", out, decryptor=plain_decrypt)
    assert manifest_digest(manifest) == result.manifest_digest
    assert result.file_count == 4
    for rel in ("a.png", "a.txt", "sub/b.jpg", "sub/b.txt"):
        assert (out / rel).read_bytes() == (root / rel).read_bytes()


def test_only_images_and_captions_travel(tmp_path):
    root = _dataset(tmp_path)
    for stray in (".env", "notes.md", "export.json", "sub/thumbs.db"):
        (root / stray).write_text("private")
    result = _pack(root, tmp_path / "ds.age")
    assert _members(result.archive) == {MANIFEST_NAME, "a.png", "a.txt", "sub/b.jpg", "sub/b.txt"}


def test_excluded_image_takes_its_caption_with_it(tmp_path):
    root = _dataset(tmp_path)
    result = _pack(root, tmp_path / "ds.age", exclude=["sub"])
    assert _members(result.archive) == {MANIFEST_NAME, "a.png", "a.txt"}
    # Excluding only the image must not leave its caption travelling alone.
    (root / "c.png").write_bytes(b"x")
    (root / "c.txt").write_text("c")
    result = _pack(root, tmp_path / "ds2.age", exclude=["c.png"])
    assert "c.txt" not in _members(result.archive)


def test_symlinks_are_not_followed_and_are_counted(tmp_path):
    root = _dataset(tmp_path)
    secret = tmp_path / "outside.png"
    secret.write_bytes(b"outside")
    (root / "link.png").symlink_to(secret)
    (root / "linkdir").symlink_to(tmp_path)
    result = _pack(root, tmp_path / "ds.age")
    assert result.skipped_links == 2
    assert not any("link" in n or "outside" in n for n in _members(result.archive))


def test_image_without_caption_is_refused(tmp_path):
    root = _dataset(tmp_path)
    (root / "a.txt").unlink()
    with pytest.raises(PackageError, match="caption"):
        _pack(root, tmp_path / "ds.age")


def test_archive_is_normalized(tmp_path):
    result = _pack(_dataset(tmp_path), tmp_path / "ds.age")
    with tarfile.open(result.archive) as t:
        for m in t.getmembers():
            assert (m.mtime, m.uid, m.gid, m.uname, m.mode) == (0, 0, 0, "", 0o600)


def test_a_tampered_file_is_detected(tmp_path):
    result = _pack(_dataset(tmp_path), tmp_path / "ds.age")
    data = result.archive.read_bytes()
    result.archive.write_bytes(data.replace(b"PIXELDATA-a.png", b"PIXELDATA-X.png"))
    with pytest.raises(PackageError, match="hash"):
        extract_archive(result.archive, tmp_path / "id", tmp_path / "pod", decryptor=plain_decrypt)


def _forge(path: Path, manifest_files, members):
    manifest = json.dumps({"version": 1, "files": manifest_files}).encode()
    with tarfile.open(path, "w") as t:
        for name, body in [(MANIFEST_NAME, manifest), *members]:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            t.addfile(info, io.BytesIO(body))


def test_path_traversal_is_refused(tmp_path):
    import hashlib
    body = b"evil"
    entry = {"path": "../evil.png", "size": 4, "sha256": hashlib.sha256(body).hexdigest()}
    forged = tmp_path / "f.age"
    _forge(forged, [entry], [("../evil.png", body)])
    with pytest.raises(PackageError, match="unsafe"):
        extract_archive(forged, tmp_path / "id", tmp_path / "pod", decryptor=plain_decrypt)
    assert not (tmp_path / "evil.png").exists()


def test_unlisted_and_missing_files_are_refused(tmp_path):
    forged = tmp_path / "f.age"
    _forge(forged, [], [("extra.png", b"x")])
    with pytest.raises(PackageError, match="does not list"):
        extract_archive(forged, tmp_path / "id", tmp_path / "pod", decryptor=plain_decrypt)
    _forge(forged, [{"path": "a.png", "size": 1, "sha256": "0"}], [])
    with pytest.raises(PackageError, match="missing"):
        extract_archive(forged, tmp_path / "id", tmp_path / "pod2", decryptor=plain_decrypt)


def test_links_inside_the_archive_are_refused(tmp_path):
    forged = tmp_path / "f.age"
    _forge(forged, [], [])
    with tarfile.open(forged, "a") as t:
        link = tarfile.TarInfo("a.png")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        t.addfile(link)
    with pytest.raises(PackageError, match="regular"):
        extract_archive(forged, tmp_path / "id", tmp_path / "pod", decryptor=plain_decrypt)


def test_ephemeral_key_never_shows_its_identity():
    out = "# created: now\n# public key: age1abc\nAGE-SECRET-KEY-1SECRET\n"
    key = generate_ephemeral_key(lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert key.recipient == "age1abc"
    assert "SECRET" not in repr(key)
    assert isinstance(key, EphemeralKey)
    with pytest.raises(PackageError):
        generate_ephemeral_key(lambda *a, **k: subprocess.CompletedProcess(a, 0, "nothing", ""))


def test_list_dataset_files_is_sorted(tmp_path):
    sel = list_dataset_files(_dataset(tmp_path), [])
    assert sel.images == sorted(sel.images)


@pytest.mark.skipif(not shutil.which("age") or not shutil.which("age-keygen"), reason="age not installed")
def test_real_age_roundtrip(tmp_path):
    key = generate_ephemeral_key()
    identity = tmp_path / "id.txt"
    identity.write_text(key.identity)
    root = _dataset(tmp_path)
    result = package_dataset(root, [], key.recipient, tmp_path / "ds.age")
    assert b"PIXELDATA" not in result.archive.read_bytes()
    extract_archive(result.archive, identity, tmp_path / "pod")
    assert (tmp_path / "pod" / "a.png").read_bytes() == (root / "a.png").read_bytes()


def test_a_member_larger_than_the_manifest_says_is_refused_before_it_is_written(tmp_path):
    import io
    import json
    import tarfile
    from contextlib import contextmanager

    from feature_pipeline.infrastructure.remote_package import MANIFEST_NAME, PackageError, extract_archive

    manifest = {"version": 1, "files": [{"path": "a.png", "size": 3, "sha256": "0" * 64}]}
    raw = json.dumps(manifest).encode()
    archive = tmp_path / "x.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo(MANIFEST_NAME)
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
        big = tarfile.TarInfo("a.png")
        big.size = 5_000_000
        tar.addfile(big, io.BytesIO(b"x" * 5_000_000))

    @contextmanager
    def plain(identity, path):
        with path.open("rb") as f:
            yield f

    dest = tmp_path / "out"
    with pytest.raises(PackageError, match="size"):
        extract_archive(archive, tmp_path / "id", dest, decryptor=plain)
    assert not (dest / "a.png").exists()


CLASSIC_OUT = "# public key: age1" + "q" * 58 + "\nAGE-SECRET-KEY-1CLASSIC\n"
PQ_OUT = "# public key: age1pq1" + "q" * 100 + "\nAGE-SECRET-KEY-PQ-1POSTQUANTUM\n"


def test_keys_are_requested_classic_so_the_pods_old_age_can_use_them():
    calls = []

    def run(args, **kw):
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, CLASSIC_OUT, "")

    key = generate_ephemeral_key(run)
    assert calls == [["age-keygen", "-pq=false"]] and key.recipient.startswith("age1")


def test_an_age_older_than_1_4_is_asked_again_without_the_flag_it_does_not_know():
    calls = []

    def run(args, **kw):
        calls.append(list(args))
        if "-pq=false" in args:
            return subprocess.CompletedProcess(args, 2, "", "flag provided but not defined: -pq")
        return subprocess.CompletedProcess(args, 0, CLASSIC_OUT, "")

    assert generate_ephemeral_key(run).identity.endswith("CLASSIC\n")
    assert calls == [["age-keygen", "-pq=false"], ["age-keygen"]]


def test_a_post_quantum_key_is_never_accepted_for_the_pod():
    with pytest.raises(PackageError, match="post-quantum"):
        generate_ephemeral_key(lambda *a, **k: subprocess.CompletedProcess(a, 0, PQ_OUT, ""))


def test_an_unrelated_keygen_failure_is_not_retried_into_a_post_quantum_key():
    calls = []

    def run(args, **kw):
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 1, "", "permission denied")

    with pytest.raises(PackageError):
        generate_ephemeral_key(run)
    assert len(calls) == 1

"""The vault drives gocryptfs; here a fake stands in for it, plus one real run when installed."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from feature_pipeline.infrastructure import vault
from feature_pipeline.infrastructure.vault import DataFolder, VaultError, VaultPaths, VaultState

PASSWORD = "correct horse battery"
KEY = "4b0a9e4f9378b7a6840bfa01dd7b3f961cfcb66f7dcbc0ffce995c3c4043c05d"


class FakeGocryptfs:
    """Plays gocryptfs, gocryptfs-xray and fusermount; 'mounting' just flips a flag."""

    def __init__(self, paths: VaultPaths) -> None:
        self.paths = paths
        self.mounted = False
        self.busy = False
        self.calls: list[list[str]] = []
        self.inputs: list[str] = []

    def is_mount(self, path: str) -> bool:
        return self.mounted and Path(path) == self.paths.mount

    def __call__(self, args: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        self.inputs.append(kw.get("input", ""))
        given = kw.get("input", "").rstrip("\n")
        tool = Path(args[0]).name

        def done(code: int, out: str = "", err: str = "") -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args, code, out, err)

        if tool == "gocryptfs" and "-init" in args:
            (self.paths.cipher / "gocryptfs.conf").write_text("{}")
            (self.paths.cipher / "gocryptfs.diriv").write_bytes(b"\0" * 16)
            return done(0)
        if tool == "gocryptfs-xray":
            return done(0, KEY + "\n") if given == PASSWORD else done(1, err="bad password")
        if tool == "gocryptfs":
            assert os.stat(self.paths.mount).st_mode & 0o200, "fusermount needs a writable mount point"
            ok = given == vault.format_master_key(KEY) if "-masterkey=stdin" in args else given == PASSWORD
            if not ok:
                return done(12, err="Password incorrect.")
            self.mounted = True
            return done(0)
        if tool == "fusermount":
            if self.busy:
                return done(1, err="fusermount: failed to unmount: Device or resource busy")
            self.mounted = False
            return done(0)
        raise AssertionError(args)


@pytest.fixture
def paths(tmp_path: Path) -> VaultPaths:
    return VaultPaths(tmp_path / "cipher", tmp_path / "mount")


@pytest.fixture
def fake(paths: VaultPaths) -> FakeGocryptfs:
    return FakeGocryptfs(paths)


def _state(paths: VaultPaths, fake: FakeGocryptfs) -> VaultState:
    return vault.status(paths, which=lambda _n: "/usr/bin/gocryptfs", is_mount=fake.is_mount)


def _verified_and_open(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    vault.create(paths, PASSWORD, run=fake)
    vault.unlock(paths, PASSWORD, run=fake)
    paths.mount.chmod(0o700)  # the fake does not mount anything over it
    vault.mark_verified(paths)


def test_without_gocryptfs_or_a_vault_the_app_is_not_gated(paths: VaultPaths) -> None:
    assert vault.status(paths, which=lambda _n: None) is VaultState.UNAVAILABLE
    assert vault.status(paths, which=lambda _n: "/usr/bin/gocryptfs") is VaultState.NONE


def test_password_rules() -> None:
    assert vault.password_problems(PASSWORD, PASSWORD) == []
    assert any("12" in p for p in vault.password_problems("short", "short"))
    assert any("coinciden" in p for p in vault.password_problems(PASSWORD, PASSWORD + "x"))
    assert any("espacios" in p for p in vault.password_problems(f" {PASSWORD}", f" {PASSWORD}"))


def test_a_master_key_is_recognised_however_it_is_pasted() -> None:
    shown = vault.format_master_key(KEY)
    assert shown.count("-") == 7
    assert vault.normalize_master_key(shown) == KEY
    assert vault.normalize_master_key(" ".join(shown.upper().split("-"))) == KEY


def test_creating_returns_the_master_key_and_leaves_it_locked(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    assert vault.create(paths, PASSWORD, run=fake) == KEY
    assert _state(paths, fake) is VaultState.LOCKED
    assert oct(os.stat(paths.mount).st_mode & 0o777) == oct(vault.LOCKED_MODE)
    assert all(PASSWORD not in " ".join(c) for c in fake.calls), "the password goes through stdin only"


def test_creating_refuses_to_overwrite(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    vault.create(paths, PASSWORD, run=fake)
    with pytest.raises(VaultError):
        vault.create(paths, PASSWORD, run=fake)


def test_a_wrong_password_does_not_open_it_and_keeps_the_mount_point_closed(
    paths: VaultPaths, fake: FakeGocryptfs
) -> None:
    vault.create(paths, PASSWORD, run=fake)
    with pytest.raises(VaultError, match="incorrecta"):
        vault.unlock(paths, "wrong password!", run=fake)
    assert _state(paths, fake) is VaultState.LOCKED
    assert os.stat(paths.mount).st_mode & 0o777 == vault.LOCKED_MODE


def test_it_stays_unverified_until_marked(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    vault.create(paths, PASSWORD, run=fake)
    vault.unlock(paths, PASSWORD, run=fake)
    assert _state(paths, fake) is VaultState.UNVERIFIED
    vault.mark_verified(paths)
    assert _state(paths, fake) is VaultState.OPEN


def test_the_master_key_opens_it_too(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    vault.create(paths, PASSWORD, run=fake)
    vault.unlock_with_master_key(paths, vault.format_master_key(KEY).upper(), run=fake)
    assert fake.mounted
    with pytest.raises(VaultError):
        vault.unlock_with_master_key(paths, "1234", run=fake)


def test_master_key_can_be_shown_again_only_with_the_password(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    vault.create(paths, PASSWORD, run=fake)
    assert vault.master_key(paths, PASSWORD, run=fake) == KEY
    with pytest.raises(VaultError):
        vault.master_key(paths, "wrong password!", run=fake)


def test_locking_a_busy_vault_says_why(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    _verified_and_open(paths, fake)
    fake.busy = True
    with pytest.raises(VaultError, match="en uso"):
        vault.lock(paths, run=fake)
    fake.busy = False
    vault.lock(paths, run=fake)
    assert os.stat(paths.mount).st_mode & 0o777 == vault.LOCKED_MODE


def test_only_an_empty_vault_can_be_discarded(paths: VaultPaths, fake: FakeGocryptfs) -> None:
    vault.create(paths, PASSWORD, run=fake)
    assert vault.can_discard(paths)
    (paths.cipher / "qeadf-SfostVxQiXHc8m4g").write_bytes(b"ciphertext")
    assert not vault.can_discard(paths)
    with pytest.raises(VaultError):
        vault.discard(paths, is_mount=fake.is_mount)
    (paths.cipher / "qeadf-SfostVxQiXHc8m4g").unlink()
    vault.discard(paths, is_mount=fake.is_mount)
    assert _state(paths, fake) is VaultState.NONE


def test_moving_a_folder_in_replaces_it_by_a_link(paths: VaultPaths, fake: FakeGocryptfs, tmp_path: Path) -> None:
    _verified_and_open(paths, fake)
    raw = tmp_path / "data" / "raw"
    (raw / "run1").mkdir(parents=True)
    (raw / "run1" / "a.png").write_bytes(b"pixels")
    folder = DataFolder("Imágenes", raw, "raw")

    vault.move_into_vault(folder, paths, is_mount=fake.is_mount)

    assert raw.is_symlink() and vault.in_vault(folder, paths)
    assert (raw / "run1" / "a.png").read_bytes() == b"pixels"
    assert not (tmp_path / "data" / "raw.xfti-old").exists()
    vault.move_into_vault(folder, paths, is_mount=fake.is_mount)  # a second time is a no-op


def test_a_folder_that_does_not_exist_yet_still_gets_its_link(
    paths: VaultPaths, fake: FakeGocryptfs, tmp_path: Path
) -> None:
    _verified_and_open(paths, fake)
    folder = DataFolder("LTX", tmp_path / "rt" / "cached_data_ltx23", "cached_data_ltx23")
    vault.move_into_vault(folder, paths, is_mount=fake.is_mount)
    assert folder.source.is_symlink() and (paths.mount / "cached_data_ltx23").is_dir()


def test_nothing_moves_into_an_unverified_vault(paths: VaultPaths, fake: FakeGocryptfs, tmp_path: Path) -> None:
    vault.create(paths, PASSWORD, run=fake)
    vault.unlock(paths, PASSWORD, run=fake)
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(VaultError):
        vault.move_into_vault(DataFolder("x", raw, "raw"), paths, is_mount=fake.is_mount)
    assert raw.is_dir() and not raw.is_symlink()


def test_a_copy_that_does_not_match_deletes_nothing(
    paths: VaultPaths, fake: FakeGocryptfs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _verified_and_open(paths, fake)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.png").write_bytes(b"pixels")
    real_copytree = shutil.copytree

    def short_copy(src: Path, dst: Path, **kw: Any) -> Any:
        out = real_copytree(src, dst, **kw)
        (Path(dst) / "a.png").write_bytes(b"pix")
        return out

    monkeypatch.setattr(vault.shutil, "copytree", short_copy)
    with pytest.raises(VaultError, match="no coincide"):
        vault.move_into_vault(DataFolder("x", raw, "raw"), paths, is_mount=fake.is_mount)
    assert (raw / "a.png").read_bytes() == b"pixels" and not raw.is_symlink()
    assert not (paths.mount / "raw").exists()


@pytest.mark.skipif(not (shutil.which("gocryptfs") and shutil.which("gocryptfs-xray")
                         and os.path.exists("/dev/fuse")), reason="gocryptfs not installed")
def test_with_the_real_gocryptfs(tmp_path: Path) -> None:
    paths = VaultPaths(tmp_path / "cipher", tmp_path / "mount")
    key = vault.create(paths, PASSWORD)
    assert vault.status(paths) is VaultState.LOCKED
    with pytest.raises(VaultError, match="incorrecta"):
        vault.unlock(paths, "wrong password!")
    vault.unlock(paths, PASSWORD)
    try:
        assert vault.status(paths) is VaultState.UNVERIFIED
        vault.mark_verified(paths)
        (paths.mount / "a.txt").write_text("hola")
        assert vault.master_key(paths, PASSWORD) == key
    finally:
        vault.lock(paths)
    assert vault.status(paths) is VaultState.LOCKED
    assert not (paths.mount / "a.txt").exists()
    assert b"hola" not in b"".join(p.read_bytes() for p in paths.cipher.iterdir() if p.is_file())
    with pytest.raises(PermissionError):
        (paths.mount / "raw").mkdir()
    vault.unlock_with_master_key(paths, vault.format_master_key(key))
    try:
        assert (paths.mount / "a.txt").read_text() == "hola"
    finally:
        vault.lock(paths)

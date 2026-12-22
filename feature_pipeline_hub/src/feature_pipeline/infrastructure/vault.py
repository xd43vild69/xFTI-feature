"""An encrypted folder for the images, unlocked from the UI with a password.

The images, and everything that decodes back into them (exported datasets, VAE latent
caches), live in a gocryptfs folder. While it is locked the disk only holds ciphertext:
file names and contents both. Unlocking mounts it for the whole machine until it is
locked again, so this protects data at rest, not from programs running while it is open.

xFTI only drives the gocryptfs binary; nothing here implements cryptography. The password
reaches gocryptfs through stdin and is never written anywhere.

Two things make a locked vault fail closed rather than leak:
- The mount point is left mode 0o500 while unmounted (fusermount needs write access, so it
  is opened up just for the mount). The data folders are symlinks into it, so a write
  attempted while locked fails with a permission error instead of creating plaintext.
- `MARKER` exists only inside a vault whose password AND master key were both confirmed.
  Until then the UI keeps the vault in its setup flow and offers no migration, so no image
  is moved into a vault the user might not be able to open again.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

MARKER = ".xfti-vault"
MIN_PASSWORD_LENGTH = 12
LOCKED_MODE = 0o500
MOUNT_MODE = 0o700
_WRONG_PASSWORD = 12  # gocryptfs' exit code for a password that does not open the config
_HEX = re.compile(r"[0-9a-f]{64}")
_EMPTY_CIPHER = {"gocryptfs.conf", "gocryptfs.diriv"}


class VaultError(Exception):
    """A vault operation that did not happen; the message is meant for the user."""


class VaultState(StrEnum):
    UNAVAILABLE = "unavailable"  # gocryptfs is not installed
    NONE = "none"  # never created: xFTI works as before
    LOCKED = "locked"
    UNVERIFIED = "unverified"  # open, but its master key was never confirmed
    OPEN = "open"


@dataclass(frozen=True)
class VaultPaths:
    cipher: Path  # what is on disk: ciphertext only
    mount: Path  # where it appears, in plaintext, while unlocked

    @property
    def conf(self) -> Path:
        return self.cipher / "gocryptfs.conf"

    @property
    def marker(self) -> Path:
        return self.mount / MARKER


def vault_paths() -> VaultPaths:
    cipher = os.environ.get("FTI_VAULT_CIPHER_DIR") or "~/.xfti-cifrado"
    mount = os.environ.get("FTI_VAULT_MOUNT_DIR") or "~/xfti-boveda"
    return VaultPaths(Path(cipher).expanduser(), Path(mount).expanduser())


def _binary(name: str) -> str:
    return shutil.which(name) or name


def status(paths: VaultPaths, *, which: Callable[[str], str | None] = shutil.which,
           is_mount: Callable[[str], bool] = os.path.ismount) -> VaultState:
    if not paths.conf.is_file():
        return VaultState.NONE if which("gocryptfs") else VaultState.UNAVAILABLE
    if not is_mount(str(paths.mount)):
        return VaultState.LOCKED
    return VaultState.OPEN if paths.marker.is_file() else VaultState.UNVERIFIED


# ── Passwords and the master key ─────────────────────────────────────────────


def password_problems(password: str, confirmation: str) -> list[str]:
    problems = []
    if len(password) < MIN_PASSWORD_LENGTH:
        problems.append(f"La contraseña debe tener al menos {MIN_PASSWORD_LENGTH} caracteres.")
    if "\n" in password or "\r" in password:
        problems.append("La contraseña no puede contener saltos de línea.")
    if password != password.strip():
        problems.append("La contraseña no puede empezar ni terminar con espacios.")
    if password != confirmation:
        problems.append("Las dos contraseñas no coinciden.")
    return problems


def normalize_master_key(text: str) -> str:
    """Accept the key as shown (groups and dashes), pasted with spaces, or in capitals."""
    return re.sub(r"[^0-9a-f]", "", text.lower())


def format_master_key(hex_key: str) -> str:
    return "-".join(hex_key[i:i + 8] for i in range(0, len(hex_key), 8))


# ── Operations ───────────────────────────────────────────────────────────────


def _cipher_is_empty(paths: VaultPaths) -> bool:
    return paths.cipher.is_dir() and {p.name for p in paths.cipher.iterdir()} <= _EMPTY_CIPHER


def create(paths: VaultPaths, password: str, *, run: Runner = subprocess.run) -> str:
    """Create the vault and return its master key (hex). It is shown once, never stored."""
    if paths.conf.exists():
        raise VaultError("Ya existe una bóveda en esa carpeta.")
    if paths.cipher.exists() and any(paths.cipher.iterdir()):
        raise VaultError(f"{paths.cipher} no está vacía.")
    if paths.mount.exists() and (not paths.mount.is_dir() or any(paths.mount.iterdir())):
        raise VaultError(f"{paths.mount} existe y no es una carpeta vacía.")
    paths.cipher.mkdir(parents=True, exist_ok=True, mode=0o700)
    done = run([_binary("gocryptfs"), "-init", "-q", str(paths.cipher)],
               input=password + "\n", capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise VaultError(f"gocryptfs no pudo crear la bóveda: {done.stderr.strip()}")
    paths.mount.mkdir(parents=True, exist_ok=True)
    paths.mount.chmod(LOCKED_MODE)
    return master_key(paths, password, run=run)


def master_key(paths: VaultPaths, password: str, *, run: Runner = subprocess.run) -> str:
    done = run([_binary("gocryptfs-xray"), "-dumpmasterkey", str(paths.conf)],
               input=password + "\n", capture_output=True, text=True, check=False)
    key = done.stdout.strip().splitlines()[-1].strip() if done.stdout.strip() else ""
    if done.returncode != 0 or not _HEX.fullmatch(key):
        raise VaultError("Contraseña incorrecta.")
    return key


def _mount(paths: VaultPaths, args: list[str], secret: str, run: Runner) -> None:
    paths.mount.mkdir(parents=True, exist_ok=True)
    paths.mount.chmod(MOUNT_MODE)  # fusermount refuses a mount point it cannot write to
    mounted = False
    try:
        done = run([_binary("gocryptfs"), "-q", *args, str(paths.cipher), str(paths.mount)],
                   input=secret + "\n", capture_output=True, text=True, check=False)
        if done.returncode == _WRONG_PASSWORD:
            raise VaultError("Contraseña incorrecta.")
        if done.returncode != 0:
            raise VaultError(f"gocryptfs no pudo abrir la bóveda: {done.stderr.strip()}")
        mounted = True
    finally:
        if not mounted:
            paths.mount.chmod(LOCKED_MODE)


def unlock(paths: VaultPaths, password: str, *, run: Runner = subprocess.run) -> None:
    _mount(paths, [], password, run)


def unlock_with_master_key(paths: VaultPaths, key: str, *, run: Runner = subprocess.run) -> None:
    hex_key = normalize_master_key(key)
    if not _HEX.fullmatch(hex_key):
        raise VaultError("Eso no es una master key: son 64 caracteres hexadecimales.")
    _mount(paths, ["-masterkey=stdin"], format_master_key(hex_key), run)


def lock(paths: VaultPaths, *, run: Runner = subprocess.run) -> None:
    done = run(["fusermount", "-u", str(paths.mount)], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        if "busy" in done.stderr.lower():
            raise VaultError("La bóveda está en uso (¿un entrenamiento, un recaption o una terminal "
                             "dentro de ella?). Ciérralo y vuelve a intentarlo.")
        raise VaultError(f"No se pudo bloquear: {done.stderr.strip()}")
    paths.mount.chmod(LOCKED_MODE)


def mark_verified(paths: VaultPaths) -> None:
    paths.marker.write_text("password and master key confirmed\n", encoding="utf-8")


def can_discard(paths: VaultPaths) -> bool:
    """Only a vault that never received a file may be thrown away from the UI."""
    return paths.conf.is_file() and _cipher_is_empty(paths)


def discard(paths: VaultPaths, *, is_mount: Callable[[str], bool] = os.path.ismount) -> None:
    if is_mount(str(paths.mount)):
        raise VaultError("Bloquea la bóveda antes de descartarla.")
    if not can_discard(paths):
        raise VaultError("La bóveda ya tiene archivos: no se descarta desde aquí.")
    for name in _EMPTY_CIPHER:
        (paths.cipher / name).unlink(missing_ok=True)


# ── Moving the data folders in ───────────────────────────────────────────────


@dataclass(frozen=True)
class DataFolder:
    label: str
    source: Path  # where xFTI reads and writes it
    name: str  # its folder inside the vault


def data_folders() -> list[DataFolder]:
    """The images and everything that decodes back into them. LoRAs and the model stay out."""
    from feature_pipeline.infrastructure.storage import data_dir, training_runtime_dir

    runtime = training_runtime_dir()
    return [
        DataFolder("Imágenes importadas", data_dir() / "raw", "raw"),
        DataFolder("Datasets exportados", runtime / "datasets", "datasets"),
        DataFolder("Caché de latentes Krea 2", runtime / "cache", "cache"),
        DataFolder("Caché de latentes LTX 2.3", runtime / "cached_data_ltx23", "cached_data_ltx23"),
    ]


def in_vault(folder: DataFolder, paths: VaultPaths) -> bool:
    return folder.source.is_symlink() and Path(os.readlink(folder.source)) == paths.mount / folder.name


def _tree_size(root: Path) -> tuple[int, int]:
    files = size = 0
    for dirpath, _dirs, names in os.walk(root):
        for name in names:
            p = Path(dirpath) / name
            if not p.is_symlink():
                files += 1
                size += p.stat().st_size
    return files, size


def folder_size(folder: DataFolder) -> int:
    return _tree_size(folder.source)[1] if folder.source.is_dir() else 0


def move_into_vault(folder: DataFolder, paths: VaultPaths, *,
                    is_mount: Callable[[str], bool] = os.path.ismount) -> None:
    """Copy into the vault, check it arrived whole, then replace the original by a symlink.

    The original is only deleted after the copy matched it file for file and byte for byte.
    A folder that does not exist yet still gets its symlink, so what xFTI writes there later
    lands in the vault too.
    """
    if not (is_mount(str(paths.mount)) and paths.marker.is_file()):
        raise VaultError("La bóveda tiene que estar desbloqueada y verificada.")
    if in_vault(folder, paths):
        return
    if folder.source.is_symlink():
        raise VaultError(f"{folder.source} ya es un enlace a otro sitio; muévelo a mano.")
    dest = paths.mount / folder.name
    if dest.exists():
        raise VaultError(f"Ya existe {dest} dentro de la bóveda.")
    partial = paths.mount / f"{folder.name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    if folder.source.is_dir():
        shutil.copytree(folder.source, partial, symlinks=True)
        if _tree_size(partial) != _tree_size(folder.source):
            shutil.rmtree(partial, ignore_errors=True)
            raise VaultError(f"La copia de {folder.label} no coincide con el original; no se borró nada.")
        partial.rename(dest)
        old = folder.source.with_name(folder.source.name + ".xfti-old")
        folder.source.rename(old)
        try:
            folder.source.symlink_to(dest, target_is_directory=True)
        except OSError:
            old.rename(folder.source)
            raise
        shutil.rmtree(old)
    else:
        dest.mkdir()
        folder.source.parent.mkdir(parents=True, exist_ok=True)
        folder.source.symlink_to(dest, target_is_directory=True)

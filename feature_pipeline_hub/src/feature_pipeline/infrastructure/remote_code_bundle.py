"""The code that goes to the pod: a fixed whitelist, packed deterministically.

The pod runs what this bundle contains, so the contents are listed by name, not discovered:
a file that is missing is an error here, and a test checks that everything the pod modules
import is in the list. The orchestrator computes the SHA-256 locally and checks it on the pod
before extracting, so what runs there is what was built here (the same trust the dataset
archive gets from its manifest).

Layout inside the tar (extract to /opt/xfti): src/feature_pipeline/..., workers/...,
pod_runtime/bootstrap.sh, ensure_age.sh and requirements.txt.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path

BUNDLE_PREFIX = "xfti"

# Relative to the hub root. A trailing "/*.py" takes that folder's modules, not its subfolders.
BUNDLE_SPEC: tuple[str, ...] = (
    "src/feature_pipeline/__init__.py",
    "src/feature_pipeline/infrastructure/__init__.py",
    "src/feature_pipeline/infrastructure/remote_package.py",
    "src/feature_pipeline/infrastructure/remote_output.py",
    "src/feature_pipeline/pod/*.py",
    "workers/_telemetry.py",
    "workers/precache_ltx23_worker.py",
    "workers/train_ltx23_worker.py",
    "workers/ltx23/*.py",
    "workers/precache_worker.py",
    "workers/train_worker.py",
    "workers/krea2/*.py",
    "pod_runtime/bootstrap.sh",
    "pod_runtime/ensure_age.sh",
    "pod_runtime/requirements.txt",
    "pod_runtime/requirements.lock",  # optional: present once hashes are generated
)
OPTIONAL = {"pod_runtime/requirements.lock"}


class BundleError(Exception):
    pass


@dataclass(frozen=True)
class Bundle:
    path: Path
    sha256: str
    files: list[str]
    size: int


def hub_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_files(root: Path) -> list[str]:
    found: list[str] = []
    for spec in BUNDLE_SPEC:
        if spec.endswith("/*.py"):
            folder = root / spec[: -len("/*.py")]
            # Hidden files are skipped: macOS leaves "._name.py" resource forks beside real ones.
            matches = sorted(p.relative_to(root).as_posix() for p in folder.glob("*.py") if not p.name.startswith("."))
            if not matches:
                raise BundleError(f"no modules found for {spec}")
            found += matches
        elif (root / spec).is_file():
            found.append(spec)
        elif spec not in OPTIONAL:
            raise BundleError(f"bundle file is missing: {spec}")
    return sorted(set(found))


def build_bundle(dest: Path, root: Path | None = None) -> Bundle:
    root = root or hub_root()
    files = resolve_files(root)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for rel in files:
            data = (root / rel).read_bytes()
            info = tarfile.TarInfo(f"{BUNDLE_PREFIX}/{rel}")
            info.size = len(data)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            # Scripts keep their executable bit; everything else is read-only.
            info.mode = 0o755 if rel.endswith(".sh") else 0o644
            tar.addfile(info, io.BytesIO(data))
    blob = buf.getvalue()
    dest.write_bytes(blob)
    return Bundle(dest, hashlib.sha256(blob).hexdigest(), files, len(blob))

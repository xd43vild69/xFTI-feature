import ast
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from feature_pipeline.infrastructure.remote_code_bundle import (
    BUNDLE_PREFIX,
    BundleError,
    build_bundle,
    hub_root,
    resolve_files,
)

ROOT = hub_root()


def test_bundle_is_deterministic_and_small(tmp_path):
    a, b = build_bundle(tmp_path / "a.tar"), build_bundle(tmp_path / "b.tar")
    assert a.sha256 == b.sha256 and a.files == b.files
    assert a.size < 3 * 1024 * 1024  # code only; the app, the UI and the models are not here


def test_bundle_holds_only_the_whitelist(tmp_path):
    bundle = build_bundle(tmp_path / "b.tar")
    with tarfile.open(bundle.path) as t:
        names = set(t.getnames())
        modes = {m.name: m.mode for m in t.getmembers()}
    assert names == {f"{BUNDLE_PREFIX}/{f}" for f in bundle.files}
    joined = " ".join(names)
    for never in ("HF_token", "streamlit", "ui/", "mcp_server", "__pycache__", ".env", "remote.toml", "minimax"):
        assert never not in joined
    # Both trainers travel, each with its own package; the hub's code for them does not.
    for needed in ("workers/train_worker.py", "workers/precache_worker.py", "workers/krea2/config.py",
                   "workers/train_ltx23_worker.py", "workers/ltx23/config.py"):
        assert f"{BUNDLE_PREFIX}/{needed}" in names
    assert modes[f"{BUNDLE_PREFIX}/pod_runtime/bootstrap.sh"] == 0o755


def test_a_missing_listed_file_is_an_error_not_a_silent_gap(tmp_path):
    (tmp_path / "src").mkdir()
    with pytest.raises(BundleError):
        resolve_files(tmp_path)


def _imports(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


def test_everything_the_pod_modules_import_from_this_repo_is_in_the_bundle():
    files = set(resolve_files(ROOT))
    for rel in [f for f in files if f.startswith("src/feature_pipeline/pod/") or f.endswith(("remote_package.py", "remote_output.py"))]:
        for module in _imports(ROOT / rel):
            if module.startswith("feature_pipeline"):
                as_file = "src/" + module.replace(".", "/") + ".py"
                as_pkg = "src/" + module.replace(".", "/") + "/__init__.py"
                assert as_file in files or as_pkg in files, f"{rel} imports {module}, not in the bundle"


def test_the_workers_local_imports_are_in_the_bundle():
    files = set(resolve_files(ROOT))
    for rel in [f for f in files if f.startswith("workers/") and f.endswith(".py")]:
        for module in _imports(ROOT / rel):
            top = module.split(".")[0]
            if top in {"ltx23", "_telemetry", "krea2"}:
                as_file = "workers/" + module.replace(".", "/") + ".py"
                as_pkg = "workers/" + module.replace(".", "/") + "/__init__.py"
                assert as_file in files or as_pkg in files, f"{rel} imports {module}, not in the bundle"


@pytest.mark.skipif(not shutil.which("bash"), reason="bash not available")
def test_bootstrap_script_is_valid_shell():
    for script in ("bootstrap.sh", "ensure_age.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "pod_runtime" / script)]).returncode == 0


def test_hidden_files_such_as_macos_resource_forks_are_never_bundled(tmp_path):
    # Real case: workers/ltx23/ holds "._config.py" beside "config.py", and it is not Python.
    for spec in ("src/feature_pipeline/pod", "workers/ltx23", "workers/krea2"):
        (tmp_path / spec).mkdir(parents=True)
        (tmp_path / spec / "real.py").write_text("x = 1")
        (tmp_path / spec / "._real.py").write_bytes(b"\x00\x05\x16\x07")
    for f in ("src/feature_pipeline/__init__.py", "src/feature_pipeline/infrastructure/__init__.py",
              "src/feature_pipeline/infrastructure/remote_package.py", "src/feature_pipeline/infrastructure/remote_output.py",
              "workers/_telemetry.py", "workers/precache_ltx23_worker.py", "workers/train_ltx23_worker.py",
              "workers/precache_worker.py", "workers/train_worker.py",
              "pod_runtime/bootstrap.sh", "pod_runtime/ensure_age.sh", "pod_runtime/requirements.txt"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("")
    assert not [f for f in resolve_files(tmp_path) if "/._" in f]

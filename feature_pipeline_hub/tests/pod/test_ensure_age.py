import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "pod_runtime" / "ensure_age.sh"

FAKE_APT = """#!{python}
import pathlib, sys
here = pathlib.Path(__file__).parent
with (here / "apt.log").open("a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
if "install" in sys.argv:
    mode = (here / "mode").read_text().strip() if (here / "mode").exists() else "ok"
    if mode == "fail":
        sys.exit(100)
    if mode == "ok":
        for name in ("age", "age-keygen"):
            p = here / name
            p.write_text("#!/bin/sh\\n")
            p.chmod(0o755)
"""


def _run(tmp_path, *, mode="ok", preinstalled=False):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    apt = bindir / "fake-apt-get"
    apt.write_text(FAKE_APT.format(python=sys.executable))
    apt.chmod(0o755)
    (bindir / "mode").write_text(mode)
    if preinstalled:
        for name in ("age", "age-keygen"):
            (bindir / name).write_text("#!/bin/sh\n")
            (bindir / name).chmod(0o755)
    # PATH holds only the fake bin directory: the script must rely on builtins and on what it installs.
    done = subprocess.run(["/bin/bash", str(SCRIPT)], capture_output=True, text=True,
                          env={"PATH": str(bindir), "XFTI_APT_GET": str(apt)})
    log = (bindir / "apt.log").read_text() if (bindir / "apt.log").exists() else ""
    return done, log


def test_nothing_is_installed_when_age_is_already_there(tmp_path):
    done, log = _run(tmp_path, preinstalled=True)
    assert done.returncode == 0 and "already installed" in done.stdout and log == ""


def test_age_is_installed_when_missing(tmp_path):
    done, log = _run(tmp_path)
    assert done.returncode == 0 and "installed" in done.stdout
    assert "update" in log and "install -y -qq age" in log


def test_a_failed_install_stops_the_bootstrap(tmp_path):
    done, _ = _run(tmp_path, mode="fail")
    assert done.returncode != 0


def test_an_install_that_leaves_age_missing_is_an_error_not_a_pass(tmp_path):
    done, _ = _run(tmp_path, mode="noop")
    assert done.returncode == 1 and "refusing to continue" in done.stderr

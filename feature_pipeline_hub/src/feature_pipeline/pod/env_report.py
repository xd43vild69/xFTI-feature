"""What the pod actually is, checked before anything is downloaded.

Which torch build, whether it carries kernels for this GPU, whether bitsandbytes can run an
NF4 kernel on it, how much RAM, disk and /dev/shm there is. The questions are exactly the
ones the test ladder exists to answer (Blackwell support, CUDA 12.8 vs 13.x, torch 2.8 vs
2.14), so the answer is printed as one event on every run, and a build that cannot work
stops the job in seconds instead of after the 107 GB download.

The torch side is probed in a subprocess of the *worker's* interpreter, which is the one
that will import torch; this process stays standard library only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MARKER = "XFTI_ENV "
PROBE_TIMEOUT_SECONDS = 180
MIN_RAM_GB_WARN = 48  # the trainer loads the 38 GB bf16 transformer into RAM before replacing it
SHM_MARGIN = 1.2
PACKAGES = ("torch", "torchvision", "diffusers", "transformers", "accelerate", "peft",
            "bitsandbytes", "safetensors", "huggingface_hub", "numpy", "pillow")

PROBE_SCRIPT = r'''
import importlib.metadata as md, json, sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out["torch"] = torch.__version__
    out["torch_cuda"] = torch.version.cuda
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["arch_list"] = list(torch.cuda.get_arch_list())
    if out["cuda_available"]:
        p = torch.cuda.get_device_properties(0)
        out["gpu"] = p.name
        out["capability"] = "%d%d" % (p.major, p.minor)
        out["vram_gb"] = round(p.total_memory / 2**30, 1)
except Exception as e:
    out["torch_error"] = type(e).__name__
versions = {}
for name in __PACKAGES__:
    try:
        versions[name] = md.version(name)
    except Exception:
        versions[name] = None
out["versions"] = versions
try:
    import bitsandbytes.functional as bnbf
    import torch
    if out.get("cuda_available"):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        bnbf.quantize_4bit(x, quant_type="nf4")
        out["bnb_nf4"] = "ok"
    else:
        out["bnb_nf4"] = "skipped: no cuda"
except Exception as e:
    msg = (str(e).splitlines() or [""])[0][:200]
    out["bnb_nf4"] = "error: %s: %s" % (type(e).__name__, msg)
print(__MARKER__ + json.dumps(out))
'''.replace("__PACKAGES__", repr(PACKAGES)).replace("__MARKER__", repr(MARKER))

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class Problem:
    level: str  # "fail" | "warn"
    id: str
    message: str


def _meminfo_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024**2, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def gather_env(workdir: Path, shm: Path, python: str | None = None, run: Runner = subprocess.run) -> dict[str, Any]:
    info: dict[str, Any] = {"os_python": sys.version.split()[0]}
    interpreter = python or os.environ.get("XFTI_WORKER_PYTHON", sys.executable)
    try:
        done = run([interpreter, "-c", PROBE_SCRIPT], capture_output=True, text=True,
                   timeout=PROBE_TIMEOUT_SECONDS, check=False)
        lines = [ln for ln in done.stdout.splitlines() if ln.startswith(MARKER)]
        info.update(json.loads(lines[-1][len(MARKER):]) if lines else {"torch_error": "probe printed nothing"})
    except (OSError, subprocess.TimeoutExpired, ValueError):
        info["torch_error"] = "probe failed"
    info["ram_gb"] = _meminfo_gb()
    info["disk_free_gb"] = round(shutil.disk_usage(workdir).free / 1e9, 1)
    shm.mkdir(parents=True, exist_ok=True)
    info["shm_free_gb"] = round(shutil.disk_usage(shm).free / 1e9, 2)
    return info


def _runs_on(capability: str, arch_list: list[str]) -> bool:
    """Whether a build with `arch_list` can run on a GPU of this compute capability.

    A cubin (`sm_XY`) runs on the same major version with an equal or higher minor, so an
    Ada card (sm_89) uses sm_86 kernels. It does not cross major versions: Blackwell's
    sm_120 needs its own cubin. PTX (`compute_XY`) is JIT-compiled for any newer GPU.
    """
    try:
        cap = int(capability)
    except ValueError:
        return False
    major, minor = divmod(cap, 10)
    for name in arch_list:
        kind, _, num = name.partition("_")
        digits = "".join(ch for ch in num if ch.isdigit())
        if not digits:
            continue
        a_major, a_minor = divmod(int(digits), 10)
        if kind == "sm" and a_major == major and a_minor <= minor:
            return True
        if kind == "compute" and int(digits) <= cap:
            return True
    return False


def evaluate(info: dict[str, Any], *, archive_bytes: int, min_free_disk_gb: float = 0) -> list[Problem]:
    """What in `info` would stop the job (fail) or deserves a look (warn)."""
    out: list[Problem] = []
    if "torch_error" in info:
        return [Problem("fail", "torch", f"torch could not be imported in the worker interpreter ({info['torch_error']})")]
    if not info.get("cuda_available"):
        return [Problem("fail", "cuda", "torch sees no CUDA device")]

    cap, arch = str(info.get("capability", "")), list(info.get("arch_list", []))
    if not _runs_on(cap, arch):
        out.append(Problem(
            "fail", "arch",
            f"torch {info.get('torch')} (CUDA {info.get('torch_cuda')}) has no kernels for this GPU "
            f"(sm_{cap}; it carries {', '.join(arch) or 'none'})"))
    if not str(info.get("bnb_nf4", "")).startswith(("ok", "skipped")):
        out.append(Problem("fail", "bitsandbytes", f"NF4 kernel check: {info.get('bnb_nf4')}"))
    shm_free = float(info.get("shm_free_gb", 0)) * 1e9
    if shm_free < archive_bytes * SHM_MARGIN:
        out.append(Problem("fail", "shm", f"/dev/shm has {shm_free / 1e9:.2f} GB free; the dataset needs ~{archive_bytes * SHM_MARGIN / 1e9:.2f} GB"))
    if min_free_disk_gb and float(info.get("disk_free_gb", 0)) < min_free_disk_gb:
        out.append(Problem("fail", "disk", f"{info.get('disk_free_gb')} GB free, {min_free_disk_gb:g} GB needed"))
    ram = info.get("ram_gb")
    if isinstance(ram, (int, float)) and ram < MIN_RAM_GB_WARN:
        out.append(Problem("warn", "ram", f"{ram} GB of RAM; loading the transformer may need ~{MIN_RAM_GB_WARN} GB"))
    return out

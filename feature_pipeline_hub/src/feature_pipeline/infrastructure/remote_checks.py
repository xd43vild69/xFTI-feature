"""Preflight checks for a remote run: local filesystem and read-only network probes.

Nothing here creates a pod, writes outside the temp probe, or sends dataset content.
Credentials are read from the environment to be sent as a header and are never put in a
message. Network access goes through an injected `HttpGet` so tests never touch the net.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from feature_pipeline.domain.preflight import Check, fail, ok, warn
from feature_pipeline.domain.remote_config import RemoteRunConfig
from feature_pipeline.infrastructure.remote_package import list_dataset_files

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MIN_OUTPUT_FREE_BYTES = 1 * 1024**3

HF_API = "https://huggingface.co/api"
RUNPOD_API = "https://api.runpod.io/v2"  # REST v1 (rest.runpod.io) no longer exists; verified 2026-12-19


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes


HttpGet = Callable[[str, dict[str, str]], HttpResponse]


def urllib_get(url: str, headers: dict[str, str]) -> HttpResponse:
    """GET with a timeout. HTTP errors come back as a status; transport errors raise OSError."""
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 - fixed https hosts
            return HttpResponse(resp.status, resp.read())
    except urllib.error.HTTPError as e:
        return HttpResponse(e.code, b"")


def _expand(path: str) -> Path:
    return Path(path).expanduser()


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


# ── Local ────────────────────────────────────────────────────────────────────


def check_dataset(config: RemoteRunConfig) -> list[Check]:
    root = _expand(config.dataset.path)
    if not root.is_dir():
        return [fail("dataset.path", "local", f"dataset folder not found: {root}",
                     "create it or fix [dataset].path")]

    out: list[Check] = []
    for e in config.dataset.exclude:
        if not (root / e).exists():
            out.append(warn("dataset.exclude", "local", f"excluded path matches nothing: {e}",
                            "check the spelling; an exclusion that matches nothing protects nothing"))

    selected = list_dataset_files(root, config.dataset.exclude)
    images, txts = selected.images, selected.captions
    if selected.skipped_links:
        out.append(warn("dataset.symlinks", "local", f"{len(selected.skipped_links)} symlink(s) will not be packaged",
                        "they can point outside the dataset; copy the real files in if you need them"))
    if not images:
        return out + [fail("dataset.images", "local", f"no images in {root} (after exclusions)",
                           "add .png/.jpg/.webp files, or relax [dataset].exclude")]

    missing = [p.name for p in images if not p.with_suffix(".txt").is_file()]
    images_stems = {p.with_suffix("") for p in images}
    orphans = [p.name for p in txts if p.with_suffix("") not in images_stems]

    if missing:
        sample = ", ".join(missing[:3])
        out.append(fail("dataset.captions", "local",
                        f"{len(missing)} image(s) without a .txt caption (e.g. {sample})",
                        "every image needs a caption file with the same name"))
    else:
        out.append(ok("dataset.captions", "local", f"{len(images)} images, all with captions"))
    if orphans:
        out.append(warn("dataset.orphans", "local", f"{len(orphans)} .txt file(s) without an image",
                        "they would be uploaded for nothing"))
    return out


def check_output_dir(config: RemoteRunConfig) -> list[Check]:
    out_dir = _expand(config.output.dir)
    if not out_dir.is_dir():
        return [fail("output.dir", "local", f"output folder not found: {out_dir}",
                     "create it first; it is not created for you")]
    if not os.access(out_dir, os.W_OK):
        return [fail("output.dir", "local", f"output folder is not writable: {out_dir}")]
    free = shutil.disk_usage(out_dir).free
    if free < MIN_OUTPUT_FREE_BYTES:
        return [fail("output.space", "local", f"only {free / 1024**3:.1f} GB free in {out_dir}",
                     "free some space; checkpoints are downloaded here")]
    dest = out_dir / config.run.name
    if dest.exists() and any(dest.iterdir()):
        return [fail("output.dest", "local", f"{dest} already holds files",
                     "the result is never mixed into a used folder: move it or change [run] name")]
    return [ok("output.dir", "local", f"{out_dir} writable, {free / 1024**3:.0f} GB free")]


def _private_key_checks(id_: str, path_str: str, dataset: Path, *, needs_age_header: bool) -> list[Check]:
    path = _expand(path_str)
    if not path.is_file():
        return [fail(id_, "local", f"key file not found: {path}")]
    out: list[Check] = []
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        out.append(fail(id_, "local", f"{path} is readable by other users (mode {mode:o})",
                        f"chmod 600 {path}"))
    if _is_inside(path, dataset):
        out.append(fail(id_, "local", "the private key is inside the dataset folder",
                        "move it out: the dataset is what gets packaged"))
    if needs_age_header:
        try:
            has_header = any(line.startswith("AGE-SECRET-KEY-")
                             for line in path.read_text(encoding="utf-8").splitlines())
        except (OSError, UnicodeDecodeError):
            has_header = False
        if not has_header:
            out.append(fail(id_, "local", f"{path} does not contain an age identity",
                            "generate one with: age-keygen -o <file>"))
    return out or [ok(id_, "local", f"{path} present, mode {mode:o}, outside the dataset")]


def check_keys(config: RemoteRunConfig) -> list[Check]:
    dataset = _expand(config.dataset.path)
    return (
        _private_key_checks("crypto.age_identity", config.crypto.age_identity, dataset, needs_age_header=True)
        + _private_key_checks("ssh.private_key", config.ssh.private_key, dataset, needs_age_header=False)
    )


def check_environment(config: RemoteRunConfig, env: dict[str, str], *, needs_runpod: bool = True) -> list[Check]:
    """Only whether each variable is set; the value is never read into a message."""
    out: list[Check] = []
    names = (config.runpod.api_key_env, config.huggingface.token_env) if needs_runpod else (config.huggingface.token_env,)
    for name in names:
        if env.get(name, "").strip():
            out.append(ok(f"env.{name}", "local", f"{name} is set"))
        else:
            out.append(fail(f"env.{name}", "local", f"{name} is not set",
                            f"run `python -m feature_pipeline.cli.remote secrets set {name}` to keep it on this machine, "
                            f"or export {name}=... in this shell (it is never stored in the config)"))
    return out


def check_tools(which: Callable[[str], str | None] | None = None) -> list[Check]:
    which = which or shutil.which  # looked up per call, so tests can replace it
    out: list[Check] = []
    for tool, hint in (("age", "install age (https://github.com/FiloSottile/age)"),
                       ("ssh", "install an OpenSSH client")):
        out.append(ok(f"tool.{tool}", "local", f"{tool} found") if which(tool)
                   else fail(f"tool.{tool}", "local", f"{tool} not found in PATH", hint))
    return out


def check_audit_log(config: RemoteRunConfig) -> list[Check]:
    parent = _expand(config.safety.audit_log).parent
    if parent.is_dir() and os.access(parent, os.W_OK):
        return [ok("safety.audit_log", "local", f"audit log folder ready: {parent}")]
    if not parent.exists():
        return [warn("safety.audit_log", "local", f"audit log folder does not exist yet: {parent}",
                     "it will be created on the first run")]
    return [fail("safety.audit_log", "local", f"audit log folder is not writable: {parent}")]


# ── Network (read-only) ──────────────────────────────────────────────────────


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "User-Agent": "xfti-remote-preflight"}


def _unreachable(id_: str, what: str) -> Check:
    return fail(id_, "network", f"could not reach {what}", "check your connection and retry")


def check_huggingface(config: RemoteRunConfig, env: dict[str, str], http: HttpGet) -> list[Check]:
    token = env.get(config.huggingface.token_env, "").strip()
    if not token:
        return []  # already reported by check_environment; nothing to probe with
    out: list[Check] = []
    try:
        who = http(f"{HF_API}/whoami-v2", _bearer(token))
    except OSError:
        return [_unreachable("hf.token", "huggingface.co")]
    if who.status != 200:
        return [fail("hf.token", "network", f"Hugging Face rejected the token (HTTP {who.status})",
                     "create a read-only token and export it again")]
    role = _hf_role(who.body)
    if role in ("write", "admin"):
        out.append(warn("hf.token", "network", f"the token has '{role}' access",
                        "use a read-only token: the pod only downloads"))
    else:
        out.append(ok("hf.token", "network", "Hugging Face token accepted"))

    total = 0
    for repo in config.huggingface.repos:
        try:
            r = http(f"{HF_API}/models/{repo}/tree/main?recursive=true", _bearer(token))
        except OSError:
            out.append(_unreachable(f"hf.repo.{repo}", "huggingface.co"))
            continue
        if r.status in (401, 403):
            out.append(fail(f"hf.repo.{repo}", "network", f"no access to {repo} (HTTP {r.status})",
                            "accept its license on the Hub with this account"))
        elif r.status == 404:
            out.append(fail(f"hf.repo.{repo}", "network", f"repo not found: {repo}"))
        elif r.status != 200:
            out.append(fail(f"hf.repo.{repo}", "network", f"{repo}: HTTP {r.status}"))
        else:
            size = _tree_size(r.body)
            total += size
            out.append(ok(f"hf.repo.{repo}", "network", f"{repo}: {size / 1e9:.1f} GB"))
    if total:
        out.append(ok("hf.download", "network",
                      f"total download if nothing is filtered: {total / 1e9:.1f} GB"))
    return out


def _hf_role(body: bytes) -> str:
    try:
        data = json.loads(body)
        return str(data.get("auth", {}).get("accessToken", {}).get("role", ""))
    except (ValueError, AttributeError):
        return ""


def _tree_size(body: bytes) -> int:
    try:
        entries = json.loads(body)
    except ValueError:
        return 0
    if not isinstance(entries, list):
        return 0
    return sum(int(e.get("size", 0)) for e in entries if isinstance(e, dict) and e.get("type") == "file")


def check_runpod(config: RemoteRunConfig, env: dict[str, str], http: HttpGet) -> list[Check]:
    key = env.get(config.runpod.api_key_env, "").strip()
    if not key:
        return []
    try:
        r = http(f"{RUNPOD_API}/pods?limit=1", _bearer(key))  # the scope a run needs: pods:read
    except OSError:
        return [_unreachable("runpod.api", "RunPod")]
    if r.status == 401:
        return [fail("runpod.api", "network", "RunPod rejected the API key (HTTP 401)",
                     "create a new key in RunPod > Settings > API Keys and run `secrets set RUNPOD_API_KEY`")]
    if r.status == 403:
        return [fail("runpod.api", "network", "the API key is valid but cannot list pods (HTTP 403)",
                     "give the key the pods read/write permission in RunPod > Settings > API Keys")]
    if r.status != 200:
        return [fail("runpod.api", "network", f"RunPod answered HTTP {r.status}")]
    return [
        ok("runpod.api", "network", "RunPod API key accepted"),
        warn("runpod.availability", "network",
             f"{config.runpod.gpu} availability, price and balance are not checked yet",
             "verify them in the RunPod console before a full run"),
        warn("runpod.image", "network", f"image not verified in the registry: {config.runpod.image}",
             "confirm the tag exists and the registry is private"),
    ]

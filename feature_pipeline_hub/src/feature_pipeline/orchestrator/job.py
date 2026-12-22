"""Turn a RemoteRunConfig into what the pod needs: its spec, its job and its commands.

Pure functions. Nothing returned here holds a secret; the HF token and the run's age
identity are added by `run.py` at the last moment and travel only on stdin.
"""

from __future__ import annotations

import shlex
from typing import Any

from feature_pipeline.application.training_service import LTX23TrainingConfig, TrainingConfig
from feature_pipeline.domain.remote_config import REPO_COUNT, RemoteRunConfig
from feature_pipeline.domain.worker_contracts import (
    LTX23PrecacheSettings,
    LTX23TrainSettings,
    PrecacheSettings,
    TrainSettings,
)
from feature_pipeline.orchestrator.interfaces import NAME_PREFIX, PodSpec

# Paths on the pod (the entrypoint owns the rest: /workspace/{model,cache,out,sealed}, /dev/shm).
REMOTE_BUNDLE = "/tmp/xfti.tar"
REMOTE_CODE_PARENT = "/opt"  # the bundle's top folder is "xfti"
REMOTE_CODE = "/opt/xfti"
REMOTE_ARCHIVE_DIR = "/workspace/in"
REMOTE_ARCHIVE = f"{REMOTE_ARCHIVE_DIR}/dataset.age"
REMOTE_VENV = "/workspace/venv"
REMOTE_RESUME = f"{REMOTE_ARCHIVE_DIR}/resume.age"
REMOTE_SEALED_DIR = "/workspace/sealed"
REMOTE_SEALED = f"{REMOTE_SEALED_DIR}/result.age"
REMOTE_RESUME_SEALED = f"{REMOTE_SEALED_DIR}/resume.age"
MIN_FREE_DISK_FRACTION = 0.7
# The local timer is the last resort, so it must not fire before the pod has had its own limit,
# the trainer's checkpoint grace (180 s) and time to seal and for us to download. It starts from
# pod creation but is re-armed when the entrypoint starts, because provisioning, upload and
# bootstrap would otherwise eat the margin and destroy a pod that is still sealing its result.
WATCHDOG_SETUP_SECONDS = 1800  # upload + bootstrap, on top of the time the pod may take to become ready
WATCHDOG_MARGIN_SECONDS = 1800  # after the pod's own limit: trainer grace + seal + download
WATCHDOG_DOWNLOAD_SECONDS = 1800  # once the entrypoint has returned: the window to fetch the result

_PATH_KEYS = ("model_id", "dataset_path", "cache_dir", "output_dir")


class JobError(Exception):
    pass


def pod_spec(config: RemoteRunConfig, attempt: int) -> PodSpec:
    r = config.runpod
    return PodSpec(
        name=f"{NAME_PREFIX}{config.run.name}-{attempt}",
        image=r.image, gpu=r.gpu, container_disk_gb=r.container_disk_gb,
        max_price_per_hour=r.max_price_per_hour, cloud=r.cloud,
    )


def build_job(config: RemoteRunConfig, dataset_digest: str, resume: dict[str, Any] | None = None) -> dict[str, Any]:
    model = config.run.model
    repos = config.huggingface.repos
    if len(repos) != REPO_COUNT[model]:
        raise JobError("[huggingface] repos must list exactly two repos: the base model, then the NF4 weights"
                       if model == "ltx23" else "[huggingface] repos must list exactly one repo for krea2")
    precache: dict[str, Any]
    train: dict[str, Any]
    if model == "ltx23":
        hf_repos = {"base": repos[0], "nf4": repos[1]}
        ltx = LTX23TrainingConfig.model_validate(config.training)
        precache = LTX23PrecacheSettings(
            model_id="", dataset_path="", cache_dir="",
            target_area=ltx.target_area, frame_rate=ltx.frame_rate,
        ).model_dump()
        train = LTX23TrainSettings(
            model_id="", dataset_path="", cache_dir="", output_dir="", project_name=config.run.name,
            **ltx.model_dump(exclude={"checkpoint_name", "target_area"}),
        ).model_dump()
    else:
        hf_repos = {"model": repos[0]}
        krea = TrainingConfig.model_validate(config.training)
        precache = PrecacheSettings(
            model_id="", dataset_path="", cache_dir="", target_area=krea.target_area,
        ).model_dump()
        train = TrainSettings(
            model_id="", dataset_path="", cache_dir="", output_dir="", checkpoint_prefix=config.run.name,
            **krea.model_dump(exclude={"checkpoint_name", "target_area"}),
        ).model_dump()
    for settings in (precache, train):  # the pod fills in its own paths
        for key in _PATH_KEYS:
            settings.pop(key, None)

    return {
        "run_name": config.run.name,
        "model": model,
        "recipient": config.crypto.age_recipient,
        "dataset_digest": dataset_digest,
        "max_runtime_hours": config.runpod.max_runtime_hours,
        "hf_repos": hf_repos,
        "precache": precache,
        "train": train,
        "stop_after": config.run.stop_after,
        "stream_checkpoints": config.output.stream_checkpoints,
        "keep_resume_state": config.output.keep_resume_state,
        **({"resume": resume} if resume else {}),
        "check_env": True,
        # The disk we pay for should be mostly free on arrival; a pod that is not is a bad host.
        "min_ram_gb": config.runpod.min_ram_gb if config.run.stop_after == "full" else 0,
        "min_free_disk_gb": round(config.runpod.container_disk_gb * MIN_FREE_DISK_FRACTION, 1),
        "min_download_mbps": config.runpod.min_download_mbps,
        "max_download_fraction": config.runpod.max_download_fraction,
    }


def prepare_command() -> str:
    return f"mkdir -p {REMOTE_ARCHIVE_DIR} {REMOTE_CODE_PARENT} && rm -rf {REMOTE_CODE}"


def hash_command() -> str:
    return f"sha256sum {REMOTE_BUNDLE}"


def extract_command() -> str:
    return f"tar -xf {REMOTE_BUNDLE} -C {REMOTE_CODE_PARENT}"


def bootstrap_command(config: RemoteRunConfig) -> str:
    env = {
        "XFTI_VENV": REMOTE_VENV,
        "XFTI_TORCH_SPEC": config.runpod.torch_spec,
        "XFTI_TORCH_INDEX": config.runpod.torch_index,
    }
    assignments = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if v)
    return f"{assignments} bash {REMOTE_CODE}/pod_runtime/bootstrap.sh"


REMOTE_WORKDIR = "/workspace"
REMOTE_SHM = "/dev/shm/xfti"
# Everything a run leaves that is about the dataset. The model and the venv are public downloads and
# stay, so a reused pod does not fetch 100 GB again; the code bundle carries no data.
_RUN_LEFTOVERS = ("in", "out", "runs", "cache", "status.json")


def cleanup_command(*, keep_sealed: bool, keep_outputs: bool = False) -> str:
    """Remove what the run left on the pod once its result is safe on this machine.

    The entrypoint already wipes the key, the decrypted dataset and the cache, and the readable
    outputs once they are sealed; this is the second, independent pass, and the only one that
    reaches the sealed files. It matters most on a pod the user created: nothing destroys it, and
    /workspace on RunPod is the volume disk, which survives a Stop. `keep_sealed` leaves the sealed
    files when one of them could not be downloaded: they are encrypted to the user's key, and they
    may be the only copy. `keep_outputs` leaves `out/` when the pod could not seal it at all: then
    it is the only copy, and unencrypted, which the run reports loudly.
    """
    leftovers = [n for n in _RUN_LEFTOVERS if not (keep_outputs and n == "out")]
    targets = [f"{REMOTE_WORKDIR}/{name}" for name in leftovers] + [REMOTE_SHM, REMOTE_BUNDLE]
    if not keep_sealed:
        targets.append(REMOTE_SEALED_DIR)
    return "rm -rf " + " ".join(shlex.quote(t) for t in targets)


def entrypoint_command() -> str:
    env = {
        "XFTI_WORKER_PYTHON": f"{REMOTE_VENV}/bin/python",
        "PYTHONPATH": f"{REMOTE_CODE}/src",
        "XFTI_WORKERS_DIR": f"{REMOTE_CODE}/workers",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",  # bars write without newlines and garble the event stream
    }
    assignments = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    # The venv's interpreter, not the system's: the entrypoint downloads the models itself (huggingface_hub),
    # and that package is installed by the bootstrap into the venv only. It needs nothing beyond the
    # standard library of its own, so the venv (which also sees the image's packages) runs it unchanged.
    return f"{assignments} {REMOTE_VENV}/bin/python -m feature_pipeline.pod.entrypoint"

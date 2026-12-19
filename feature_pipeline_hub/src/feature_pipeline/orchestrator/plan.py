"""What `dry-run` shows: what would leave this machine and the most it could cost. No pod, no network."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from feature_pipeline.domain.remote_config import RemoteRunConfig
from feature_pipeline.infrastructure.remote_package import list_dataset_files

# Measured on 2026-12-18 with the staged downloads (docs/REMOTE_TRAINING.md); `validate` reads the real figure.
MODEL_DOWNLOAD_GB_ESTIMATE = 107
PRECACHE_DOWNLOAD_GB_ESTIMATE = 64  # base model without the transformer, measured


@dataclass(frozen=True)
class Plan:
    images: int
    captions: int
    upload_bytes: int
    excluded: list[str]
    skipped_links: int
    pod_name: str
    gpu: str
    disk_gb: int
    image: str
    max_hours: float
    max_attempts: int
    max_cost_per_attempt: float
    download_gb: int
    stop_after: str
    resume_bytes: int = 0

    @property
    def max_cost(self) -> float:
        return self.max_cost_per_attempt * self.max_attempts


def _resume_bytes(config: RemoteRunConfig) -> int:
    if not config.run.resume_from:
        return 0
    root = Path(config.run.resume_from).expanduser()
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) if root.is_dir() else 0


def build_plan(config: RemoteRunConfig) -> Plan:
    files = list_dataset_files(Path(config.dataset.path).expanduser(), config.dataset.exclude)
    sized = files.images + files.captions
    r = config.runpod
    return Plan(
        images=len(files.images), captions=len(files.captions),
        upload_bytes=sum(p.stat().st_size for p in sized), excluded=list(config.dataset.exclude),
        skipped_links=len(files.skipped_links), pod_name=f"xfti-{config.run.name}-<n>", gpu=r.gpu,
        disk_gb=r.container_disk_gb, image=r.image, max_hours=r.max_runtime_hours,
        max_attempts=r.max_attempts, max_cost_per_attempt=r.max_price_per_hour * r.max_runtime_hours,
        download_gb=PRECACHE_DOWNLOAD_GB_ESTIMATE if config.run.stop_after == "precache" else MODEL_DOWNLOAD_GB_ESTIMATE,
        stop_after=config.run.stop_after,
        resume_bytes=_resume_bytes(config),
    )


def format_plan(plan: Plan) -> str:
    lines = [
        "Plan (nothing has been created):",
        f"  upload     {plan.images} images + {plan.captions} captions, {plan.upload_bytes / 1e6:.1f} MB, encrypted with a per-run age key",
        *([f"  resume     continues an earlier LoRA: {plan.resume_bytes / 1e6:.1f} MB more to upload"] if plan.resume_bytes else []),
        f"  excluded   {', '.join(plan.excluded) if plan.excluded else 'nothing'}"
        + (f"; {plan.skipped_links} symlink(s) skipped" if plan.skipped_links else ""),
        f"  pod        {plan.pod_name}: {plan.gpu}, {plan.disk_gb} GB disk, Secure Cloud, SSH only",
        f"  image      {plan.image}",
        f"  download   ~{plan.download_gb} GB of models from Hugging Face, inside the pod",
        f"  time limit {plan.max_hours:g} h per pod, up to {plan.max_attempts} pod(s)",
        f"  max cost   ${plan.max_cost_per_attempt:.2f} per pod, ${plan.max_cost:.2f} at most (price cap x time limit)",
        *([f"  stops      after the {plan.stop_after}: no training, no LoRA is produced"] if plan.stop_after != "full" else []),
        "  result     encrypted to your public key in the pod, downloaded, verified and opened here; "
        "the pod is destroyed only after that",
    ]
    return "\n".join(lines)

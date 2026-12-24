"""Orchestrates a training run: pre-cache (blocking, short) then train (detached, long).

Builds the settings dicts the ported workers (workers/precache_worker.py,
workers/train_worker.py) expect and launches them through training_runner. Only
the keys this project actually wants to control are set explicitly — every other
field falls back to the worker's own DEFAULTS, exactly as it does for a bare
train_settings.json in LoRAlab (see `_cfg()` in train_worker.py).
"""

import csv
import json
import os
import re
import shutil
import sqlite3
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from feature_pipeline.application import export_service
from feature_pipeline.domain import checkpoint_log, cost, image_loss, run_verdict, train_log
from feature_pipeline.domain.naming import slugify
from feature_pipeline.domain.worker_contracts import (
    LTX23PrecacheSettings,
    LTX23TrainSettings,
    ModelArch,
    PrecacheSettings,
    TrainSettings,
)
from feature_pipeline.infrastructure import checkpoint_files
from feature_pipeline.infrastructure import ingestion_repository as ingestion_repo
from feature_pipeline.infrastructure import training_repository as repo
from feature_pipeline.infrastructure import training_runner
from feature_pipeline.infrastructure.model_prerequisites import (
    ModelPrerequisitesMissingError,
    check_model_status,
    default_model_dir,
)
from feature_pipeline.infrastructure.storage import training_runtime_dir, write_caption_sidecar

WORKERS_DIR = Path(__file__).resolve().parents[3] / "workers"
PRECACHE_SCRIPT_KREA2 = WORKERS_DIR / "precache_worker.py"
TRAIN_SCRIPT_KREA2 = WORKERS_DIR / "train_worker.py"
PRECACHE_SCRIPT_LTX23 = WORKERS_DIR / "precache_ltx23_worker.py"
TRAIN_SCRIPT_LTX23 = WORKERS_DIR / "train_ltx23_worker.py"

PRECACHE_SCRIPT = PRECACHE_SCRIPT_KREA2
TRAIN_SCRIPT = TRAIN_SCRIPT_KREA2

PRECACHE_SETTINGS_ENV = "PRECACHE_SETTINGS_PATH"  # name LoRAlab's own script reads
TRAIN_SETTINGS_ENV = "TRAIN_SETTINGS_PATH"

PRECACHE_TIMEOUT_SECONDS = 20 * 60  # pre-cache is I/O + VAE-encode bound, minutes not hours

# The three files krea2.state.CheckpointManager.has_checkpoint() requires before it will
# restore anything. `current_step.txt` is written last (see that module's commit
# protocol), so all three present means the checkpoint they describe is complete.
STEP_FILE = "current_step.txt"
OPTIMIZER_STATE_FILE = "optimizer.pt"
RESUME_ADAPTER = Path("resume_checkpoint") / "adapter_model.safetensors"


def precache_script_for(target_model: ModelArch = "krea2") -> Path:
    return PRECACHE_SCRIPT_LTX23 if target_model == "ltx23" else PRECACHE_SCRIPT


def train_script_for(target_model: ModelArch = "krea2") -> Path:
    return TRAIN_SCRIPT_LTX23 if target_model == "ltx23" else TRAIN_SCRIPT


class TrainingConfig(BaseModel):
    """LoRA hyperparameters chosen in the UI (Krea 2).

    Bounds are enforced here rather than only by the Streamlit widgets, so a value
    that would waste a run (zero steps, a negative learning rate) is rejected at
    the point it is built.
    """

    model_config = ConfigDict(frozen=True)

    checkpoint_name: str = ""
    target_area: int = Field(default=1024 * 1024, gt=0)
    total_steps: int = Field(default=1500, gt=0)
    lr: float = Field(default=1.0e-4, gt=0)
    lora_rank: int = Field(default=48, gt=0)
    lora_alpha: int = Field(default=48, gt=0)
    batch_size: int = Field(default=1, gt=0)
    grad_accum_steps: int = Field(default=1, gt=0)
    save_every: int = Field(default=250, gt=0)
    seed: int = Field(default=42, ge=0)
    warmup_steps: int = Field(default=60, ge=0)
    warmup_units: Literal["updates", "micro_steps", "ratio"] = "micro_steps"
    lr_scheduler: Literal["cosine", "constant", "linear", "cosine_with_restarts", "step"] = "cosine"
    lr_num_cycles: int = Field(default=3, gt=0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    sampler: Literal["epoch", "legacy"] = "epoch"
    lora_dtype: Literal["bf16", "fp32"] = "fp32"
    high_precision_targets: bool = True
    lora_target: Literal["all", "attn", "attn+ff"] = "all"
    optimizer: Literal["adamw8bit_paged", "adamw8bit", "adamw", "adamw_fused", "muon"] = "adamw8bit_paged"
    optimizer_betas: list[float] = Field(default_factory=lambda: [0.9, 0.999])
    optimizer_eps: float = Field(default=1e-8, gt=0.0)
    loraplus_lr_ratio: float = Field(default=2.0, ge=1.0, le=32.0)
    timestep_sampling: Literal["sigmoid", "krea2_shift", "logit_normal"] = "sigmoid"
    timestep_weighting: Literal["none", "bell", "half_bell"] = "none"
    content_or_style: Literal["balanced", "content", "style"] = "balanced"
    noise_offset: float = Field(default=0.0, ge=0.0)
    caption_dropout_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    dop_weight: float = Field(default=0.0, ge=0.0, le=2.0)
    use_ema: bool = False
    ema_decay: float = Field(default=0.98, gt=0.0, lt=1.0)
    ema_device: Literal["cpu", "cuda"] = "cpu"
    gradient_checkpointing: bool = True
    gradient_checkpointing_interval: int = Field(default=1, ge=1, le=28)
    activation_offload: bool = True
    compile_transformer: bool = True


class LTX23TrainingConfig(BaseModel):
    """LTX 2.3 LoRA hyperparameters chosen in the UI."""

    model_config = ConfigDict(frozen=True)

    checkpoint_name: str = ""
    # Resolution of the VAE pre-cache. Hub-side only: the trainer reads each latent's own
    # shape, so this goes to the pre-cache worker and never into the train settings.
    # 768^2 is the largest area measured on 12 GB (11.06 GB peak, attention
    # only: FF adds to it); 512^2 left a face only a few latent cells wide. Mirrors workers/ltx23/config.py DEFAULTS: keep them in step.
    target_area: int = Field(default=768 * 768, gt=0)
    total_steps: int = Field(default=3000, gt=0)
    lr: float = Field(default=2.0e-4, gt=0)
    lora_rank: int = Field(default=32, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    batch_size: int = Field(default=1, gt=0)
    grad_accum_steps: int = Field(default=1, gt=0)
    save_every: int = Field(default=250, gt=0)
    seed: int = Field(default=314159, ge=0)
    warmup_steps: int = Field(default=100, ge=0)
    min_lr_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.001, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    frame_rate: float = 24.0
    max_text_tokens: int = 384
    # False = attention + FF, on every new run. True exists to continue an adapter trained on
    # attention alone, whose shape no longer matches a model with FF adapters.
    lora_only_attn: bool = False
    cast_frozen_bf16: bool = True
    use_audio_loss: bool = False
    low_vram_12gb: bool = True
    activation_offload: bool = True
    gradient_checkpointing: bool = True
    loss_chunk_elements: int = 2000000
    lora_key_prefix: str = "diffusion_model."
    preview_every: int = 0
    preview_steps: int = 30
    preview_cfg: float = 3.0
    timestep_sampling: Literal["shifted_logit_normal", "logit_normal", "uniform"] = "shifted_logit_normal"
    timestep_shift: float = Field(default=1.0, gt=0.0)
    use_loss_weighting: bool = False
    caption_dropout_prob: float = Field(default=0.05, ge=0.0, le=1.0)
    conditioning_mode: Literal["t2v", "i2v"] = "t2v"
    lr_schedule: Literal["constant_with_warmup", "cosine"] = "constant_with_warmup"
    cond_noise_prob: float = Field(default=0.15, ge=0.0, le=1.0)
    cond_noise_scale: float = Field(default=0.03, ge=0.0)
    use_ema: bool = True
    use_dora: bool = False
    preview_mode: Literal["gen", "recon", "onestep"] = "gen"
    preview_vae_fp32: bool = True


def merge_training_config_overrides(
    current: dict, overrides: dict, target_model: str = "krea2"
) -> tuple[dict, list[str]]:
    """Merge a pasted JSON blueprint onto `current`, validated via the model's own config bounds.

    `target_model` picks the config class: `"ltx23"` validates against
    `LTX23TrainingConfig`, anything else against the Krea 2 `TrainingConfig`. The two share
    field names with different allowed values (`timestep_sampling`, for one), so validating
    one model's blueprint against the other's class rejects perfectly good defaults.

    Returns (new_config_dict, ignored_extra_keys). Raises pydantic.ValidationError if a
    known field's value has the wrong type or is out of bounds — callers should reject the
    whole apply and surface that message rather than commit a partially-invalid config.
    """
    model_cls: type[BaseModel] = (
        LTX23TrainingConfig if target_model == "ltx23" else TrainingConfig
    )
    known = set(model_cls.model_fields)
    extra_keys = sorted(set(overrides) - known)
    merged = {**current, **{k: v for k, v in overrides.items() if k in known}}
    return model_cls(**merged).model_dump(), extra_keys


class PrecacheFailed(RuntimeError):
    """Pre-cache exited non-zero or timed out; the caller should not launch training."""


def finalize_dead_run(conn: sqlite3.Connection, run: repo.TrainingRun, *, fallback_status: str) -> None:
    """Move a 'running' row whose process has exited to its real status, with telemetry.

    Reads the worker_finished/worker_failed line workers/_telemetry.py prints as
    its last line of output (see training_runner.read_lifecycle_event) and uses
    it as the source of truth for status, duration and cost — falling back to
    `fallback_status` with no telemetry if the process died too hard to print
    one (killed, machine restart, or a run launched before this existed).

    The CSV is read first, and unconditionally. A killed run prints no lifecycle
    line but — because krea2.metrics flushes every row as it writes it — still
    leaves a complete train_log.csv, and that is exactly the run whose real step
    count you most want to know. Doing this after the early return below would
    skip it in precisely that case.
    """
    _persist_train_log_metrics(conn, run)

    event = training_runner.read_lifecycle_event(run.log_path)
    if event is None:
        repo.update_training_run_status(conn, run.training_run_id, fallback_status)
        return

    status = "completed" if event.get("event") == "worker_finished" else "failed"
    gpu_seconds = float(event.get("gpu_seconds") or 0.0)
    repo.update_training_run_status(
        conn,
        run.training_run_id,
        status,
        duration_seconds=float(event.get("duration_seconds") or 0.0),
        gpu_seconds=gpu_seconds,
        cost_estimate=cost.estimate_cost(gpu_seconds, cost.gpu_hourly_rate()),
        error_message=str(event.get("error", "")),
    )


def save_verdict(
    conn: sqlite3.Connection,
    training_run_id: str,
    *,
    rating: int,
    best_step: int | None,
    tags: Sequence[str] = (),
    note: str = "",
) -> run_verdict.RunVerdict:
    """Validate and store the operator's verdict on a run that is no longer running.

    Raises ValueError for an unknown run, a run still in flight (its weights are not
    final, so judging them would be judging a moving target), or an invalid verdict.
    """
    run = repo.get_training_run(conn, training_run_id)
    if run is None:
        raise ValueError(f"Unknown training run: {training_run_id}")
    if run.status == "running":
        raise ValueError("A run that is still training cannot be given a verdict yet.")
    verdict = run_verdict.RunVerdict(
        rating=rating, best_step=best_step, tags=tuple(tags), note=note.strip()
    )
    repo.record_verdict(conn, training_run_id, verdict.model_dump(mode="json"))
    return verdict


def clear_verdict(conn: sqlite3.Connection, training_run_id: str) -> None:
    repo.record_verdict(conn, training_run_id, {})


def dataset_dir_for(dataset_name: str) -> Path:
    return training_runtime_dir() / "datasets" / dataset_name


def cache_dir_for(dataset_name: str, target_model: ModelArch = "krea2") -> Path:
    prefix = "cached_data_ltx23" if target_model == "ltx23" else "cache"
    return training_runtime_dir() / prefix / dataset_name


def cached_target_area(dataset_name: str, target_model: ModelArch = "krea2") -> int | None:
    """The resolution this dataset's cache was built at, or None if it cannot be told.

    Read from the cache manifest the pre-cache worker writes. A cache built before the
    manifest recorded `target_area` has no such key, and reads as unknown rather than as
    a guess — the caller only warns on a *known* mismatch.
    """
    cache_dir = cache_dir_for(dataset_name, target_model)
    try:
        if target_model == "ltx23":
            # LTX 2.3's worker writes cache_info.json with the keys at the top level.
            info = json.loads((cache_dir / "cache_info.json").read_text(encoding="utf-8"))
            area = info["target_area"]
        else:
            manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
            area = manifest["config"]["target_area"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return area if isinstance(area, int) and area > 0 else None


def model_dir_for(target_model: ModelArch = "krea2") -> Path:
    return default_model_dir(target_model)


_VERSIONED_NAME = re.compile(r"^(.+)_v(\d+)$")


@dataclass(frozen=True)
class DatasetVersionConflict:
    """A versioned dataset (`{prefix}_v{N}`) whose captions still say an earlier
    sibling version's name — the usual cause is copying an older version's
    images/captions forward to seed the new one instead of recapturing them.
    """

    current_name: str
    stale_trigger_word: str
    affected_files: int
    suggested_next_version: str


def _caption_files_containing_word(dataset_dir: Path, word: str) -> list[Path]:
    pattern = re.compile(r"\b" + re.escape(word) + r"\b")
    return [
        p for p in sorted(dataset_dir.glob("*.txt"))
        if pattern.search(p.read_text(encoding="utf-8"))
    ]


def detect_dominant_trigger_word_in_dataset(dataset_dir: Path) -> str | None:
    """Read the leading token/word of .txt caption files in dataset_dir to detect the dominant trigger word."""
    if not dataset_dir.is_dir():
        return None
    counts: dict[str, int] = {}
    for txt_file in dataset_dir.glob("*.txt"):
        try:
            content = txt_file.read_text(encoding="utf-8").strip()
            if not content:
                continue
            first_part = content.split(",")[0].strip()
            if first_part and len(first_part.split()) <= 2:
                counts[first_part] = counts.get(first_part, 0) + 1
        except Exception:
            continue
    if not counts:
        return None
    return max(counts, key=lambda k: counts[k])


@dataclass(frozen=True)
class TriggerWordValidationResult:
    """Outcome of validating a trigger word before launching or saving."""

    is_valid: bool
    conflict_reason: str | None = None
    suggested_unique: str | None = None
    collision_with: str | None = None


def suggest_next_unique_trigger_word(
    conn: sqlite3.Connection, trigger_word: str, current_run_id: str = ""
) -> str:
    """Find the next available versioned trigger word that does not collide in SQLite or on disk."""
    base = trigger_word.strip()
    match = re.match(r"^(.+)_v(\d+)$", base)
    if match:
        prefix, ver_str = match.groups()
        ver = int(ver_str)
    else:
        prefix = base
        ver = 1

    candidate_ver = ver + 1
    datasets_root = training_runtime_dir() / "datasets"
    while candidate_ver < 1000:
        candidate = f"{prefix}_v{candidate_ver}"
        collision = ingestion_repo.find_trigger_word_collision(conn, current_run_id, candidate)
        folder = datasets_root / candidate if datasets_root.is_dir() else None
        if not collision and (folder is None or not folder.is_dir()):
            return candidate
        candidate_ver += 1
    return f"{prefix}_v{ver + 1}"


def validate_trigger_word_uniqueness(
    conn: sqlite3.Connection,
    current_run_id: str,
    current_concept_name: str,
    trigger_word: str,
) -> TriggerWordValidationResult:
    """Verify that `trigger_word` is non-empty, contains valid characters,
    and is not already claimed by another concept in SQLite or dataset folder on disk.
    """
    cleaned = trigger_word.strip()
    if not cleaned:
        suggested = f"{slugify(current_concept_name)}_v1" if current_concept_name else "concept_v1"
        return TriggerWordValidationResult(
            is_valid=False,
            conflict_reason="El trigger word no puede estar vacío.",
            suggested_unique=suggested,
        )

    # Must be valid identifier characters (letters, numbers, underscore, hyphen)
    if not re.match(r"^[A-Za-z0-9_-]+$", cleaned):
        sanitized = slugify(cleaned) or f"{slugify(current_concept_name)}_v1"
        return TriggerWordValidationResult(
            is_valid=False,
            conflict_reason="El trigger word contiene caracteres inválidos. Solo se permiten letras, números y guiones bajos (sin espacios ni comas).",
            suggested_unique=sanitized,
        )

    # Check collision in SQLite database across all other runs/concepts
    colliding_name = ingestion_repo.find_trigger_word_collision(conn, current_run_id, cleaned)
    if colliding_name:
        suggested = suggest_next_unique_trigger_word(conn, cleaned, current_run_id)
        return TriggerWordValidationResult(
            is_valid=False,
            conflict_reason=f"El trigger word '{cleaned}' ya está en uso por el dataset/concepto '{colliding_name}'. Cada concepto debe tener un trigger word único.",
            suggested_unique=suggested,
            collision_with=colliding_name,
        )

    # Check collision against existing dataset folders on disk (other than current concept)
    datasets_root = training_runtime_dir() / "datasets"
    if datasets_root.is_dir():
        for folder in datasets_root.iterdir():
            if folder.is_dir() and folder.name != current_concept_name:
                dominant = detect_dominant_trigger_word_in_dataset(folder)
                if dominant and dominant.lower() == cleaned.lower():
                    suggested = suggest_next_unique_trigger_word(conn, cleaned, current_run_id)
                    return TriggerWordValidationResult(
                        is_valid=False,
                        conflict_reason=f"El trigger word '{cleaned}' ya es utilizado por los captions del dataset en disco '{folder.name}'.",
                        suggested_unique=suggested,
                        collision_with=folder.name,
                    )

    return TriggerWordValidationResult(is_valid=True)


def _next_available_version(taken_versions: set[int], start_from: int) -> int:
    """First version number >= start_from not already claimed by a sibling dataset.

    Walks forward one at a time rather than returning max(taken) + 1, so a gap
    (v1, v2, v4 on disk — v3 deleted or never used) is offered before jumping
    past it to v5.
    """
    candidate = start_from
    while candidate in taken_versions:
        candidate += 1
    return candidate


def detect_dataset_version_conflict(dataset_name: str) -> DatasetVersionConflict | None:
    """Look for a stale earlier-version name baked into `dataset_name`'s captions.

    Only versioned names (`{prefix}_v{N}`) are considered. Sibling versions are
    found on disk under training_runtime/datasets/ — same prefix, any version
    number — which is what catches a dataset duplicated forward from an older
    export: the folder is correctly named `{prefix}_v2`, but its .txt captions
    still read `{prefix}_v1` because that text was copied along with the images.
    Checks the most recent earlier sibling first, since that's the most likely
    source of a forward-copy.
    """
    match = _VERSIONED_NAME.match(dataset_name)
    if match is None:
        return None
    prefix, current_version_str = match.groups()
    current_version = int(current_version_str)

    dataset_dir = dataset_dir_for(dataset_name)
    if not dataset_dir.is_dir():
        return None

    datasets_root = training_runtime_dir() / "datasets"
    if not datasets_root.is_dir():
        return None
    sibling_pattern = re.compile(rf"^{re.escape(prefix)}_v(\d+)$")
    sibling_versions = [
        int(m.group(1))
        for entry in datasets_root.iterdir()
        if entry.is_dir() and (m := sibling_pattern.match(entry.name))
    ]
    if not sibling_versions:
        return None

    earlier_versions = sorted(
        (v for v in sibling_versions if v != current_version), reverse=True
    )
    for version in earlier_versions:
        candidate = f"{prefix}_v{version}"
        affected = _caption_files_containing_word(dataset_dir, candidate)
        if affected:
            next_version = _next_available_version(
                set(sibling_versions), current_version + 1
            )
            suggested_next_version = f"{prefix}_v{next_version}"
            return DatasetVersionConflict(
                current_name=dataset_name,
                stale_trigger_word=candidate,
                affected_files=len(affected),
                suggested_next_version=suggested_next_version,
            )
    return None


def update_captions_in_dataset_dir(dataset_dir: Path, old_word: str, new_word: str) -> int:
    """Replace `old_word` with `new_word` (whole-word match) across every caption
    under dataset_dir. Reuses storage.write_caption_sidecar so each rewrite gets
    the same atomic-write-plus-one-time-backup guarantee as any other caption
    edit — passing the .txt path itself as the "image path" is safe, since
    `.with_suffix(".txt")` on an already-.txt path is a no-op. Returns how many
    files actually changed.
    """
    pattern = re.compile(r"\b" + re.escape(old_word) + r"\b")
    updated = 0
    for txt_path in sorted(dataset_dir.glob("*.txt")):
        text = txt_path.read_text(encoding="utf-8")
        new_text = pattern.sub(new_word, text)
        if new_text != text:
            write_caption_sidecar(str(txt_path), new_text)
            updated += 1
    return updated


def sync_dataset_captions_with_trigger_word(
    dataset_dir: Path, trigger_word: str, old_trigger_word: str | None = None
) -> int:
    """Ensure every .txt file in dataset_dir starts with `{trigger_word}, `.
    If old_trigger_word is present or if there's a leading trigger tag, replaces it;
    otherwise prepends `{trigger_word}, `. Returns how many files actually changed.
    """
    trigger_word = trigger_word.strip()
    if not trigger_word or not dataset_dir.is_dir():
        return 0

    updated = 0
    for txt_path in sorted(dataset_dir.glob("*.txt")):
        try:
            text = txt_path.read_text(encoding="utf-8").strip()
            if not text:
                new_text = f"{trigger_word},"
            else:
                parts = [p.strip() for p in text.split(",") if p.strip()]
                if not parts:
                    new_text = f"{trigger_word},"
                else:
                    first_token = parts[0]
                    if first_token == trigger_word:
                        new_text = text
                    elif old_trigger_word and (first_token == old_trigger_word or old_trigger_word in first_token):
                        parts[0] = trigger_word
                        new_text = ", ".join(parts)
                    elif len(first_token.split()) <= 2 and ("_" in first_token or first_token.isalnum()):
                        parts[0] = trigger_word
                        new_text = ", ".join(parts)
                    else:
                        new_text = f"{trigger_word}, {text}"

                if old_trigger_word and old_trigger_word != trigger_word:
                    pattern = re.compile(r"\b" + re.escape(old_trigger_word) + r"\b")
                    new_text = pattern.sub(trigger_word, new_text)

            if new_text != text:
                write_caption_sidecar(str(txt_path), new_text)
                updated += 1
        except Exception:
            continue
    return updated


def start_training(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    dataset_name: str,
    trigger_word: str,
    config: TrainingConfig | LTX23TrainingConfig,
    target_model: ModelArch = "krea2",
) -> str:
    """Run pre-cache to completion, then launch training detached."""
    dataset_path = dataset_dir_for(dataset_name)
    cache_dir = cache_dir_for(dataset_name, target_model=target_model)
    model_dir = model_dir_for(target_model=target_model)

    # 0. Validate trigger word uniqueness
    val_res = validate_trigger_word_uniqueness(conn, dataset_run_id, dataset_name, trigger_word)
    if not val_res.is_valid:
        raise ValueError(f"Trigger word inválido o duplicado: {val_res.conflict_reason}")

    # 1. Auto-export curated active (non-excluded) samples to dataset directory on disk
    ingestion_run = ingestion_repo.load_ingestion_run(conn, dataset_run_id)
    if ingestion_run is not None:
        export_service.export_active_samples(ingestion_run, dataset_name)

    # 2. Guarantee all dataset captions on disk start with the active trigger_word
    sync_dataset_captions_with_trigger_word(dataset_path, trigger_word)

    # 3. Synchronize SQLite database metadata
    try:
        ingestion_repo.update_run_trigger_word(conn, dataset_run_id, trigger_word)
    except Exception:
        pass

    status = check_model_status(target_model=target_model, custom_dir=model_dir)
    if not status.is_ready:
        raise ModelPrerequisitesMissingError(
            f"Cannot start training: Base model '{target_model}' prerequisites are missing. {status.message}"
        )

    _run_precache_blocking(
        conn,
        dataset_run_id=dataset_run_id,
        model_dir=model_dir,
        dataset_path=dataset_path,
        cache_dir=cache_dir,
        trigger_word=trigger_word,
        target_model=target_model,
        target_area=config.target_area,
    )

    return _launch_train(
        conn,
        dataset_run_id=dataset_run_id,
        dataset_name=dataset_name,
        model_dir=model_dir,
        dataset_path=dataset_path,
        cache_dir=cache_dir,
        trigger_word=trigger_word,
        config=config,
        target_model=target_model,
    )


def launch_precache(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    dataset_name: str,
    trigger_word: str,
    target_model: ModelArch = "krea2",
) -> str:
    """Launch pre-cache detached and return its training_run_id immediately.

    The non-blocking counterpart to `start_training`'s first phase, for callers
    (like the MCP server) that cannot afford to block a request thread for up to
    `PRECACHE_TIMEOUT_SECONDS`. Poll completion with `precache_status`.
    """
    dataset_path = dataset_dir_for(dataset_name)
    cache_dir = cache_dir_for(dataset_name, target_model=target_model)
    model_dir = model_dir_for(target_model=target_model)

    status = check_model_status(target_model=target_model, custom_dir=model_dir)
    if not status.is_ready:
        raise ModelPrerequisitesMissingError(
            f"Cannot start pre-cache: Base model '{target_model}' prerequisites are missing. {status.message}"
        )

    return _launch_precache(
        conn,
        dataset_run_id=dataset_run_id,
        model_dir=model_dir,
        dataset_path=dataset_path,
        cache_dir=cache_dir,
        trigger_word=trigger_word,
        target_model=target_model,
    )


def precache_status(conn: sqlite3.Connection, training_run_id: str) -> str:
    """Poll a pre-cache job launched via `launch_precache`.

    Returns "running", "completed", or "failed". The first call to observe the
    process has exited self-heals the stored row (same telemetry backfill as
    `finalize_dead_run`) so later calls just read back the settled status.
    """
    run = repo.get_training_run(conn, training_run_id)
    if run is None:
        raise ValueError(f"No such training run: {training_run_id}")
    if run.status != "running":
        return run.status
    if training_runner.is_process_alive(run.pid):
        return "running"

    log_text, _ = training_runner.read_log_tail(run.log_path)
    if "Pre-caching finished" in log_text or "Pre-cache LTX 2.3 completado" in log_text:
        finalize_dead_run(conn, run, fallback_status="completed")
        return "completed"
    finalize_dead_run(conn, run, fallback_status="failed")
    return "failed"


def is_training_active(conn: sqlite3.Connection) -> bool:
    """Whether a training-runtime job (pre-cache/train/progressive/curate) is
    running right now — the GPU can only do one heavy job at a time.

    Self-healing: a 'running' row whose process actually died (crash, machine
    restart) is corrected to 'failed' here rather than blocking the GPU forever.
    """
    run = repo.find_running_training_run(conn)
    if run is None:
        return False
    if training_runner.is_process_alive(run.pid):
        return True
    finalize_dead_run(conn, run, fallback_status="failed")
    return False


def stop_training(conn: sqlite3.Connection, training_run_id: str) -> None:
    """Send SIGINT to a running job's process and mark its row 'stopped', with telemetry.

    A stopped run leaves 'running' immediately, which means finalize_dead_run —
    the only other place telemetry is written — never revisits it: is_training_active
    and the progress panel both look for status 'running'. So whatever is recorded
    here is all this run will ever have, and a deliberately stopped run is the very
    case where "how far did it actually get" matters most.

    The CSV is read straight after the signal without waiting for the process to
    go: the per-row flush means everything but the single in-flight step is
    already on disk. `duration_seconds` is measured hub-side, from launch to stop
    request, rather than by the worker — a slightly different quantity from a
    completed run's, and a much better one than NULL.
    """
    run = repo.get_training_run(conn, training_run_id)
    if run is None:
        raise ValueError(f"No such training run: {training_run_id}")
    training_runner.stop_process(run.pid)

    _persist_train_log_metrics(conn, run)

    elapsed = (datetime.now(timezone.utc) - run.started_at).total_seconds()
    repo.update_training_run_status(
        conn,
        training_run_id,
        "stopped",
        duration_seconds=elapsed,
        gpu_seconds=elapsed,
        cost_estimate=cost.estimate_cost(elapsed, cost.gpu_hourly_rate()),
    )


def _launch_precache(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    model_dir: Path,
    dataset_path: Path,
    cache_dir: Path,
    trigger_word: str,
    target_model: ModelArch = "krea2",
    target_area: int | None = None,
) -> str:
    precache_run_id = str(uuid.uuid4())
    run_dir = training_runtime_dir() / "runs" / f"precache-{precache_run_id}"
    script = precache_script_for(target_model)

    if target_model == "ltx23":
        ltx_settings = LTX23PrecacheSettings(
            model_id=str(model_dir),
            dataset_path=str(dataset_path),
            cache_dir=str(cache_dir),
            trigger_word=trigger_word,
        )
        if target_area is not None:
            ltx_settings = ltx_settings.model_copy(update={"target_area": target_area})
        settings = ltx_settings.model_dump()
    else:
        precache_kwargs: dict[str, object] = {
            "model_id": str(model_dir),
            "dataset_path": str(dataset_path),
            "cache_dir": str(cache_dir),
            "trigger_word": trigger_word,
        }
        if target_area is not None:
            precache_kwargs["target_area"] = target_area
        settings = PrecacheSettings(**precache_kwargs).model_dump()  # type: ignore[arg-type]

    pid, log_path = training_runner.launch(
        script,
        settings,
        run_dir,
        PRECACHE_SETTINGS_ENV,
        extra_env={"FTI_RUN_ID": precache_run_id},
    )
    return repo.create_training_run(
        conn,
        dataset_run_id=dataset_run_id,
        kind="precache",
        pid=pid,
        log_path=log_path,
        config=settings,
    )


def _run_precache_blocking(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    model_dir: Path,
    dataset_path: Path,
    cache_dir: Path,
    trigger_word: str,
    target_model: ModelArch = "krea2",
    target_area: int | None = None,
) -> None:
    training_run_id = _launch_precache(
        conn,
        dataset_run_id=dataset_run_id,
        model_dir=model_dir,
        dataset_path=dataset_path,
        cache_dir=cache_dir,
        trigger_word=trigger_word,
        target_model=target_model,
        target_area=target_area,
    )
    run = repo.get_training_run(conn, training_run_id)
    assert run is not None

    deadline = time.monotonic() + PRECACHE_TIMEOUT_SECONDS
    while training_runner.is_process_alive(run.pid):
        if time.monotonic() > deadline:
            training_runner.stop_process(run.pid)
            repo.update_training_run_status(conn, training_run_id, "failed")
            raise PrecacheFailed(f"Pre-cache did not finish within {PRECACHE_TIMEOUT_SECONDS}s")
        time.sleep(0.5)

    status = precache_status(conn, training_run_id)
    if status != "completed":
        log_text, _ = training_runner.read_log_tail(run.log_path)
        tail = "\n".join(log_text.splitlines()[-15:])
        raise PrecacheFailed(
            f"Pre-cache failed for dataset {dataset_path.name}:\n{tail}"
        )


def launch_train(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    dataset_name: str,
    trigger_word: str,
    config: TrainingConfig | LTX23TrainingConfig,
    target_model: ModelArch = "krea2",
) -> str:
    """Launch the training phase detached, given pre-cache has already completed."""
    dataset_path = dataset_dir_for(dataset_name)
    cache_dir = cache_dir_for(dataset_name, target_model=target_model)
    model_dir = model_dir_for(target_model=target_model)

    status = check_model_status(target_model=target_model, custom_dir=model_dir)
    if not status.is_ready:
        raise ModelPrerequisitesMissingError(
            f"Cannot start training: Base model '{target_model}' prerequisites are missing. {status.message}"
        )

    return _launch_train(
        conn,
        dataset_run_id=dataset_run_id,
        dataset_name=dataset_name,
        model_dir=model_dir,
        dataset_path=dataset_path,
        cache_dir=cache_dir,
        trigger_word=trigger_word,
        config=config,
        target_model=target_model,
    )


@dataclass(frozen=True)
class ResumePoint:
    """A previous train run whose on-disk state can be continued.

    `step` is the last step the trainer committed, so a resumed run picks up at
    `step + 1`. `total_steps` is what that run was originally aiming for — the UI
    needs it because resuming at or past it is a no-op the trainer refuses.
    """

    training_run_id: str
    output_dir: Path
    step: int
    total_steps: int
    status: str
    started_at: datetime
    # Excluded from eq/hash: a frozen dataclass derives __hash__ from its compared
    # fields, and a dict in there would make instances unhashable — which breaks the
    # moment one is handed to a widget as an option. training_run_id identifies it.
    config: dict = field(compare=False)
    # "exact" — the run's own resume_checkpoint/optimizer.pt, restorable in full and the
    # only thing resume_training will ever touch. "warm" — one of the per-step exports,
    # weights only. Defaults to "exact" so every pre-existing construction site (and
    # find_resume_points itself) keeps its meaning unchanged.
    kind: str = "exact"
    # The `{prefix}_step_N.safetensors` a warm point starts from; None when kind is
    # "exact", where the state lives in output_dir itself.
    source_export: Path | None = None


class ResumeUnavailable(RuntimeError):
    """The requested run has no restorable checkpoint, or nothing left to run."""


def checkpoint_step(output_dir: Path) -> int | None:
    """The step a run's checkpoint sits at, or None if there isn't a complete one.

    Mirrors krea2.state.CheckpointManager.has_checkpoint() deliberately: this is
    the hub's read-only preview of the decision the trainer will make for itself
    once it starts, so the two must agree on what counts as restorable.
    """
    if not (output_dir / OPTIMIZER_STATE_FILE).is_file():
        return None
    if not (output_dir / RESUME_ADAPTER).is_file():
        return None
    try:
        return int((output_dir / STEP_FILE).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def find_resume_points(conn: sqlite3.Connection, dataset_run_id: str) -> list[ResumePoint]:
    """Every train run of this dataset that still has a checkpoint on disk, newest first.

    Driven by the `training_runs` rows rather than by scanning the runtime
    directory, so each entry keeps the hyperparameters it was launched with —
    resuming has to reuse them, since a changed rank or alpha makes the saved
    adapter fail to load.

    One entry per `output_dir`, not per row. A resume reuses its parent's output_dir by
    design, so N launches of one lineage share a single checkpoint — offering it N times
    would be N identical choices leading to the identical relaunch. Rows arrive
    newest-first, so the one kept is the latest launch, whose config carries whatever
    `total_steps` was last raised to.
    """
    points: list[ResumePoint] = []
    seen: set[Path] = set()
    for run in repo.list_training_runs(conn, dataset_run_id=dataset_run_id):
        if run.kind != "train" or run.status == "running":
            continue
        raw_output_dir = run.config.get("output_dir")
        if not raw_output_dir:
            continue
        output_dir = Path(raw_output_dir)
        if output_dir in seen:
            continue
        seen.add(output_dir)
        step = checkpoint_step(output_dir)
        if step is None:
            continue
        points.append(
            ResumePoint(
                training_run_id=run.training_run_id,
                output_dir=output_dir,
                step=step,
                total_steps=int(run.config.get("total_steps") or 0),
                status=run.status,
                started_at=run.started_at,
                config=run.config,
            )
        )
    return points


def model_arch_of(config: Mapping[str, object]) -> ModelArch:
    """Which trainer a stored run's settings belong to.

    LTX 2.3 settings carry keys Krea 2's never do. Runs are only comparable within one
    architecture: loss scale, step time and gradient norm differ by an order of magnitude.
    """
    return "ltx23" if ("lora_key_prefix" in config or "max_text_tokens" in config) else "krea2"


def resume_training(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    resume_point: ResumePoint,
    total_steps: int,
) -> str:
    """Continue a previous run from its checkpoint, into a fresh training_runs row.

    The relaunch keeps the original `output_dir`, which is what makes this a
    resume at all: that is where the trainer looks for the checkpoint, appends
    train_log.csv (krea2.metrics opens it in append mode for exactly this case)
    and rotates per-step exports. Only the settings/log pair is new, so the
    original run's log survives instead of being truncated by the relaunch.

    Every hyperparameter is carried over untouched apart from `total_steps` —
    the one thing you must be able to raise, since a checkpoint at the original
    target has nothing left to run.
    """
    step = checkpoint_step(resume_point.output_dir)
    if step is None:
        raise ResumeUnavailable(
            f"No complete checkpoint under {resume_point.output_dir} anymore."
        )
    if total_steps <= step:
        raise ResumeUnavailable(
            f"Checkpoint is at step {step}; total_steps must be greater than that "
            f"to have anything left to train (got {total_steps})."
        )

    config = dict(resume_point.config)
    target_model = model_arch_of(config)
    _run_precache_blocking(
        conn,
        dataset_run_id=dataset_run_id,
        model_dir=Path(config["model_id"]),
        dataset_path=Path(config["dataset_path"]),
        cache_dir=Path(config["cache_dir"]),
        trigger_word=config.get("trigger_word", ""),
        target_model=target_model,
    )

    if target_model == "ltx23":
        # A row stored without the key trained attention only, the default until FF became one.
        settings = LTX23TrainSettings(
            **{"lora_only_attn": True, **config, "total_steps": total_steps}
        ).model_dump()
    else:
        settings = TrainSettings(**{**config, "total_steps": total_steps}).model_dump()
    run_dir = training_runtime_dir() / "runs" / f"train-{uuid.uuid4()}"

    pid, log_path = training_runner.launch(
        train_script_for(target_model),
        settings,
        run_dir,
        TRAIN_SETTINGS_ENV,
        extra_env={"FTI_RUN_ID": str(uuid.uuid4())},
    )
    return repo.create_training_run(
        conn,
        dataset_run_id=dataset_run_id,
        kind="train",
        pid=pid,
        log_path=log_path,
        config=settings,
    )


class ForkUnavailable(RuntimeError):
    """A fork was requested that cannot be launched as asked."""


# Hyperparameters pinned to the parent on every fork, and never accepted as an
# override. lora_rank/lora_alpha/model_id are hard constraints — the copied adapter
# would fail to load against different ones (same reason resume_training carries
# them). The rest are the confounder this whole feature exists to avoid: lr,
# lr_scheduler, lr_num_cycles and warmup_steps jointly determine the learning rate at
# every step past the fork, so two sibling branches with different total_steps are
# already on different points of their cosine tail before either of them touches a
# single differing image. batch_size/grad_accum_steps/seed change what a "step" even
# samples. Only total_steps (unavoidable — it's what "further training" means) and
# save_every (only changes save cadence, not learning) are accepted overrides.
_FORK_PINNED_KEYS = (
    "model_id", "lr", "lr_scheduler", "lr_num_cycles", "min_lr_ratio",
    "warmup_steps", "warmup_units", "lora_rank", "lora_alpha", "lora_target",
    "lora_dtype", "high_precision_targets", "sampler", "seed",
    "batch_size", "grad_accum_steps", "optimizer", "optimizer_betas", "optimizer_eps", "loraplus_lr_ratio",
    "timestep_sampling", "timestep_weighting", "content_or_style", "noise_offset", "caption_dropout_rate", "dop_weight",
    "use_ema", "ema_decay", "ema_device",
    "gradient_checkpointing", "gradient_checkpointing_interval", "activation_offload", "compile_transformer",
)


@dataclass(frozen=True)
class BranchSpec:
    """What distinguishes one forked branch from its siblings."""

    label: str
    dataset_name: str
    trigger_word: str
    dataset_content_hash: str = ""
    weight_profile: dict = field(default_factory=dict)


def find_fork_points(conn: sqlite3.Connection, *, dataset_run_id: str) -> list[ResumePoint]:
    """Every step of this dataset's past runs that a branch can start from.

    Two kinds, and the difference is not cosmetic. The **exact** points are what
    find_resume_points returns: a run's `resume_checkpoint/` plus `optimizer.pt`, which
    restore the optimizer moments, RNG streams and sampler position along with the
    weights. There is at most one per run, because `krea2.state` rewrites both in place
    on every save — a finished 3000-step run offers step 3000 and nothing else.

    The **warm** points are the per-step `.safetensors` exports, which is why they exist
    here at all: they are the only surviving record of steps 300, 600, 900… and forking
    mid-run is the whole point of the feature. They carry weights alone, so a branch
    started from one has a cold optimizer. That does not invalidate a sibling comparison
    — every branch off the same point is equally cold, so the delta between them is
    still the data intervention — but it does mean such a branch cannot be read against
    the *parent's* own curve past that step, which is why the UI pushes a control branch.

    Ordered newest run first, and within a run by step descending, so the head of the
    list is the most recent state available. The exact point of a run sorts ahead of its
    own warm points at the same step: with both on offer the restorable one always wins.
    """
    points: list[ResumePoint] = []
    for exact in find_resume_points(conn, dataset_run_id):
        points.append(exact)
        points.extend(_warm_fork_points(exact))
    return points


def _warm_fork_points(exact: ResumePoint) -> list[ResumePoint]:
    """The per-step exports under a run's output_dir, newest step first.

    Skips any export at the exact point's own step: they are the same weights, and the
    restorable version is strictly better. Skips the FINAL export for the same reason —
    it duplicates the last per-step file (see `domain.checkpoint_log.reconstruct`, which
    merges the pair for exactly this reason).
    """
    warm: list[ResumePoint] = []
    for info in checkpoint_files.list_checkpoint_files(exact.output_dir):
        if info.is_final or info.step >= exact.step or info.step <= 0:
            continue
        warm.append(
            replace(exact, step=info.step, kind="warm", source_export=info.path)
        )
    return sorted(warm, key=lambda point: point.step, reverse=True)


def fork_training(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    fork_point: ResumePoint,
    branch: BranchSpec,
    total_steps: int,
    save_every: int | None = None,
) -> str:
    """Branch a previous run's checkpoint into an independent training lineage.

    Unlike resume_training, this mints a *fresh* output_dir and copies the parent's
    checkpoint into it rather than reusing the parent's in place. That is the whole
    difference, and it is what makes N sibling branches possible from one checkpoint:
    the parent is left untouched and re-forkable, and each branch gets its own
    train_log.csv/val_log.csv/checkpoint_log.csv instead of appending to a shared one.

    A `fork_point.kind` of "warm" starts from a per-step export instead: same fresh
    output_dir, same pinned hyperparameters, but the branch begins with a cold optimizer
    because that is all those files contain. See find_fork_points for what that costs.

    `branch.dataset_name` must point at a dataset the branch's own export already
    wrote (see export_service.export_branch_dataset) — this function launches
    training against it, it does not create it.
    """
    if fork_point.kind == "warm":
        if fork_point.source_export is None or not fork_point.source_export.is_file():
            raise ForkUnavailable(
                f"The export this branch would start from is gone: "
                f"{fork_point.source_export}."
            )
        step = fork_point.step
    else:
        step = checkpoint_step(fork_point.output_dir) or 0
        if step == 0:
            raise ForkUnavailable(
                f"No complete checkpoint under {fork_point.output_dir} anymore."
            )
    if total_steps <= step:
        raise ForkUnavailable(
            f"Checkpoint is at step {step}; total_steps must be greater than that "
            f"to have anything left to train (got {total_steps})."
        )

    parent_config = dict(fork_point.config)
    parent_dataset_name = Path(str(parent_config.get("dataset_path", ""))).name
    if branch.dataset_name == parent_dataset_name:
        raise ForkUnavailable(
            "A branch cannot reuse its parent's dataset folder — exporting into it "
            "would delete the parent's images out from under it."
        )

    run_dir = training_runtime_dir() / "runs" / f"train-{uuid.uuid4()}"
    output_dir = run_dir / "checkpoints"

    # Re-verify rather than trust a clean return: a half-staged start reads as "nothing
    # to restore" to the trainer, which would then train the branch from step 0 without
    # complaint — this is the entire safety story for the staging below.
    try:
        if fork_point.kind == "warm":
            assert fork_point.source_export is not None  # narrowed above
            staged_step = checkpoint_files.materialize_warm_start(
                step_export=fork_point.source_export,
                adapter_config=(
                    fork_point.output_dir / "resume_checkpoint" / "adapter_config.json"
                ),
                destination_dir=output_dir,
                step=step,
                source_label=str(fork_point.source_export),
            )
            verified = checkpoint_files.warm_start_step(output_dir)
        else:
            staged_step = checkpoint_files.copy_resume_state(
                fork_point.output_dir, output_dir
            )
            verified = checkpoint_step(output_dir)
    except (OSError, ValueError) as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise ForkUnavailable(f"Could not stage the parent checkpoint: {exc}") from exc

    if staged_step != step or verified != step:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise ForkUnavailable("Checkpoint staging did not verify; aborting the fork.")

    dataset_path = dataset_dir_for(branch.dataset_name)
    cache_dir = cache_dir_for(branch.dataset_name)
    parent_prefix = str(parent_config.get("checkpoint_prefix") or dataset_run_id)

    overrides = {key: parent_config[key] for key in _FORK_PINNED_KEYS if key in parent_config}
    settings_dict = {
        **parent_config,
        **overrides,
        "dataset_path": str(dataset_path),
        "cache_dir": str(cache_dir),
        "output_dir": str(output_dir),
        "trigger_word": branch.trigger_word,
        "checkpoint_prefix": f"{parent_prefix}__{slugify(branch.label)}",
        "total_steps": total_steps,
    }
    if save_every is not None:
        settings_dict["save_every"] = save_every
    settings = TrainSettings(**settings_dict).model_dump()

    _run_precache_blocking(
        conn,
        dataset_run_id=dataset_run_id,
        model_dir=Path(settings["model_id"]),
        dataset_path=dataset_path,
        cache_dir=cache_dir,
        trigger_word=branch.trigger_word,
    )

    pid, log_path = training_runner.launch(
        TRAIN_SCRIPT,
        settings,
        run_dir,
        TRAIN_SETTINGS_ENV,
        extra_env={"FTI_RUN_ID": str(uuid.uuid4())},
    )
    return repo.create_training_run(
        conn,
        dataset_run_id=dataset_run_id,
        kind="train",
        pid=pid,
        log_path=log_path,
        config=settings,
        experiment=repo.ExperimentLineage(
            parent_training_run_id=fork_point.training_run_id,
            fork_step=step,
            branch_label=branch.label,
            dataset_content_hash=branch.dataset_content_hash,
            weight_profile=branch.weight_profile,
        ),
    )


def _launch_train(
    conn: sqlite3.Connection,
    *,
    dataset_run_id: str,
    dataset_name: str,
    model_dir: Path,
    dataset_path: Path,
    cache_dir: Path,
    trigger_word: str,
    config: TrainingConfig | LTX23TrainingConfig,
    target_model: ModelArch = "krea2",
) -> str:
    training_run_id_hint = str(uuid.uuid4())
    run_dir = training_runtime_dir() / "runs" / f"train-{training_run_id_hint}"
    output_dir = run_dir / "checkpoints"
    script = train_script_for(target_model)

    if isinstance(config, LTX23TrainingConfig) or target_model == "ltx23":
        settings = LTX23TrainSettings(
            model_id=str(model_dir),
            dataset_path=str(dataset_path),
            cache_dir=str(cache_dir),
            output_dir=str(output_dir),
            trigger_word=trigger_word,
            project_name=config.checkpoint_name or dataset_name,
            **config.model_dump(exclude={"checkpoint_name", "target_area"}),
        ).model_dump()
    else:
        settings = TrainSettings(
            model_id=str(model_dir),
            dataset_path=str(dataset_path),
            cache_dir=str(cache_dir),
            output_dir=str(output_dir),
            trigger_word=trigger_word,
            checkpoint_prefix=config.checkpoint_name or dataset_name,
            **config.model_dump(exclude={"checkpoint_name", "target_area"}),
        ).model_dump()

    pid, log_path = training_runner.launch(
        script,
        settings,
        run_dir,
        TRAIN_SETTINGS_ENV,
        extra_env={"FTI_RUN_ID": training_run_id_hint},
    )

    return repo.create_training_run(
        conn,
        dataset_run_id=dataset_run_id,
        kind="train",
        pid=pid,
        log_path=log_path,
        config=settings,
    )


def training_log_csv_path(training_run: repo.TrainingRun) -> Path:
    """Where train_worker.py writes train_log.csv: inside the run's output_dir.

    Read from the stored settings rather than derived from the log's location,
    because a resumed run keeps the *original* run's output_dir while getting a
    log of its own — the two stop being siblings. Falls back to the old layout
    for rows written before output_dir was recorded.
    """
    output_dir = training_run.config.get("output_dir")
    if output_dir:
        return Path(output_dir) / "train_log.csv"
    return Path(training_run.log_path).parent / "checkpoints" / "train_log.csv"


def read_train_log_summary(
    training_run: repo.TrainingRun,
) -> train_log.TrainLogSummary | None:
    """Summarise this run's train_log.csv, or None if there is nothing usable there.

    The I/O half of domain.train_log: this finds and streams the file, the domain
    decides what its numbers mean. Streamed rather than read whole because a run at
    grad_accum_steps=1 leaves one row per step, which for a long run is six figures.

    Every failure returns None and none of them raise, because every caller is
    finishing a run and none of them can do anything useful with the exception: the
    file is absent for a run that died before its first optimizer update, or whose
    runtime directory has since been reclaimed, and the last line is routinely half
    written when the process was killed mid-row.
    """
    if training_run.kind != "train":
        # precache_status finalizes pre-cache runs through the same path, and those
        # have no output_dir at all — the fallback would point somewhere arbitrary.
        return None
    try:
        with training_log_csv_path(training_run).open(newline="", encoding="utf-8") as handle:
            records = train_log.parse_rows(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return train_log.summarize(records) if records else None


def checkpoint_log_csv_path(training_run: repo.TrainingRun) -> Path:
    """Where krea2.metrics.CheckpointLog writes checkpoint_log.csv.

    Sibling of train_log.csv inside output_dir, so it is resolved the same way and
    inherits the same reason for it: a resumed run appends to the original run's file
    while writing its own log elsewhere.
    """
    output_dir = training_run.config.get("output_dir")
    if output_dir:
        return Path(output_dir) / "checkpoint_log.csv"
    return Path(training_run.log_path).parent / "checkpoints" / "checkpoint_log.csv"


def image_loss_csv_path(training_run: repo.TrainingRun) -> Path:
    """Where krea2.metrics.ImageLossLog writes image_loss.csv — sibling of train_log.csv,
    resolved from output_dir for the same reason a resume's rows land in its parent's."""
    output_dir = training_run.config.get("output_dir")
    if output_dir:
        return Path(output_dir) / "image_loss.csv"
    return Path(training_run.log_path).parent / "checkpoints" / "image_loss.csv"


def read_image_loss_summary(
    training_run: repo.TrainingRun,
) -> image_loss.ImageLossSummary | None:
    """Rank this run's images by how badly they are being fit, or None if it cannot.

    Same contract as read_checkpoint_log_summary: streamed, never raises, absent for any
    run that predates the log. Not persisted to the database — unlike the checkpoint log
    there is no snapshot to fall back on, because the CSV is the record and it lives in
    output_dir for as long as the run does.
    """
    if training_run.kind != "train":
        return None
    try:
        with image_loss_csv_path(training_run).open(newline="", encoding="utf-8") as handle:
            records = image_loss.parse_rows(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return image_loss.summarize(records)


def validation_log_csv_path(training_run: repo.TrainingRun) -> Path:
    """Where train_worker.py writes val_log.csv — sibling of train_log.csv.

    No summarizer alongside this one: domain/train_log.py states outright that it
    never reads val_log.csv, and the branch-comparison view charts the raw column
    rather than a scalar summary.
    """
    output_dir = training_run.config.get("output_dir")
    if output_dir:
        return Path(output_dir) / "val_log.csv"
    return Path(training_run.log_path).parent / "checkpoints" / "val_log.csv"


def read_checkpoint_log_summary(
    training_run: repo.TrainingRun,
) -> checkpoint_log.CheckpointLogSummary | None:
    """Summarise this run's checkpoint_log.csv, or None if there is nothing usable.

    The I/O half of domain.checkpoint_log, and the same contract as
    read_train_log_summary: streamed, never raises, absent for any run that predates
    checkpoint logging or died before writing its first checkpoint.
    """
    if training_run.kind != "train":
        return None
    try:
        path = checkpoint_log_csv_path(training_run)
        with path.open(newline="", encoding="utf-8") as handle:
            records = checkpoint_log.parse_rows(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    return checkpoint_log.summarize(records) if records else None


def reconstruct_checkpoint_log_summary(
    launches: Sequence[repo.TrainingRun],
) -> checkpoint_log.CheckpointLogSummary | None:
    """Infer a training's spans from the checkpoints it left, for runs with no log.

    The last resort behind read_checkpoint_log_summary and the stored snapshot: every
    run launched before the trainer logged its saves has nothing but the
    `.safetensors` files themselves. Their mtimes bracket the work between them, and
    their headers carry the step and the image count.

    The launches are passed whole because their `started_at` is what makes a resumed
    run come out right — anchoring each launch's first span to when that process
    started, instead of charging it the hours the previous one lay dead.
    """
    if not launches:
        return None
    latest = launches[-1]
    if latest.kind != "train":
        return None

    output_dir = latest.config.get("output_dir")
    if not output_dir:
        return None

    files = checkpoint_files.list_checkpoint_files(Path(output_dir))
    if not files:
        return None

    starts = [
        (run.training_run_id, run.started_at.timestamp())
        for run in launches
        if run.started_at is not None
    ]
    save_every = latest.config.get("save_every")
    records = checkpoint_log.reconstruct(
        [
            checkpoint_log.CheckpointFile(
                step=info.step,
                written_at=info.written_at,
                num_images=info.num_images,
                epoch=info.epoch,
                is_final=info.is_final,
            )
            for info in files
        ],
        launches=starts,
        save_every=int(save_every) if save_every else None,
    )
    if not records:
        return None
    return checkpoint_log.summarize(records, reconstructed=True)


def _persist_train_log_metrics(
    conn: sqlite3.Connection, training_run: repo.TrainingRun
) -> None:
    """Store what the run's CSVs say, if either says anything.

    Both snapshots go in one statement, but neither is required: a run killed before
    its first checkpoint has a train_log and no checkpoint_log, and a run launched
    before checkpoint logging existed has the first and never the second.
    """
    summary = read_train_log_summary(training_run)
    checkpoints = read_checkpoint_log_summary(training_run)
    if summary is None and checkpoints is None:
        return
    repo.record_train_log_metrics(
        conn,
        training_run.training_run_id,
        steps_executed=summary.steps_executed if summary is not None else None,
        metrics=summary.model_dump(mode="json") if summary is not None else {},
        checkpoint_metrics=(
            checkpoints.model_dump(mode="json") if checkpoints is not None else {}
        ),
    )


@dataclass(frozen=True)
class LoraCleanupPlan:
    """What deleting a dataset's trained LoRAs would remove, computed without removing it.

    `blocked_reason` is set when a training of this dataset is still running; the
    caller must not delete in that case (the trainer is writing into those folders).
    """

    files: tuple[Path, ...] = ()
    total_bytes: int = 0
    blocked_reason: str = ""


def plan_lora_cleanup(conn: sqlite3.Connection, dataset_run_id: str) -> LoraCleanupPlan:
    """Every `.safetensors` a dataset's trainings left on disk.

    Per training run's `output_dir`: the per-step exports and FINAL at its top level,
    plus the PEFT adapter under `resume_checkpoint/`. Nothing else — logs, CSVs and the
    optimizer state stay, since only the weights are what costs real disk.

    Only folders under `<training_runtime>/runs/` are considered. `output_dir` is read
    from stored settings, which could name anywhere; a cleanup must never follow one
    out of the folders the hub created itself. Symlinks are skipped, never followed.
    """
    runs = repo.list_training_runs(conn, dataset_run_id=dataset_run_id)
    for run in runs:
        if run.status == "running" and training_runner.is_process_alive(run.pid):
            return LoraCleanupPlan(
                blocked_reason="A training of this dataset is still running. Stop it first."
            )

    runs_root = (training_runtime_dir() / "runs").resolve()
    output_dirs: dict[Path, None] = {}
    for run in runs:
        raw = run.config.get("output_dir")
        if not raw:
            continue
        resolved = Path(raw).resolve()
        if runs_root in resolved.parents:
            output_dirs[resolved] = None

    files: list[Path] = []
    for output_dir in output_dirs:
        for folder in (output_dir, output_dir / "resume_checkpoint"):
            try:
                entries = sorted(folder.iterdir())
            except OSError:
                continue
            files.extend(
                p
                for p in entries
                if p.suffix == ".safetensors" and p.is_file() and not p.is_symlink()
            )

    total = 0
    for path in files:
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return LoraCleanupPlan(files=tuple(files), total_bytes=total)


def delete_lora_files(plan: LoraCleanupPlan) -> tuple[int, int, list[str]]:
    """Delete a plan's files. Returns (files deleted, bytes freed, error messages)."""
    if plan.blocked_reason:
        return 0, 0, [plan.blocked_reason]

    deleted = 0
    freed = 0
    errors: list[str] = []
    for path in plan.files:
        try:
            size = path.stat().st_size
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        deleted += 1
        freed += size
    return deleted, freed, errors

"""Step 5: launch and monitor a training run against the exported dataset.

Pre-cache is short (I/O + VAE-encode bound) and runs synchronously, blocking
the Start button while it finishes; training itself is hours long and runs
detached, so progress is read back from disk/SQLite on every refresh — this
page works the same whether it's the tab that launched the run or a fresh
browser session hours later.
"""

import json
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pydantic import ValidationError

import state
from components import gpu_panel, image_zoom
from feature_pipeline.application import dataset_service, export_service, training_service
from feature_pipeline.domain import cost, naming, run_health, run_verdict
from feature_pipeline.domain.curation_report import Tier, WeightProfile, tier_counts
from feature_pipeline.domain.models import DatasetSample, IngestionRun
from feature_pipeline.infrastructure import checkpoint_files
from feature_pipeline.infrastructure.app_settings import display_path
from feature_pipeline.infrastructure import training_repository as training_repo
from feature_pipeline.infrastructure import training_runner
from feature_pipeline.infrastructure.database import get_connection
from feature_pipeline.infrastructure.model_prerequisites import (
    ModelPrerequisitesMissingError,
    check_model_status,
    download_model_prerequisites,
    get_saved_hf_token,
    save_hf_token,
)

LOG_TAIL_BYTES = 8000


# Type scale for the hand-written HTML cards below. They bypass Streamlit's theme,
# so these rem values (relative to the theme's baseFontSize) are the only thing
# keeping them in step with the rest of the UI. Nothing here goes under 0.82rem.
_FS_LABEL = "0.82rem"    # uppercase micro-labels
_FS_SUB = "0.85rem"      # secondary text beside a value
_FS_BODY = "0.92rem"     # descriptions, badges, recommendations
_FS_VALUE = "1rem"       # headline numbers
_FS_TITLE = "1.05rem"    # card title
_FS_TRIGGER = "1.15rem"  # trigger word
_FS_ICON = "1.35rem"


@contextmanager
def _db():
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def _launch_config_state(run_id: str, target_model: str = "krea2") -> dict:
    key = f"train_launch_config_{run_id}_{target_model}"
    if key not in st.session_state:
        if target_model == "ltx23":
            st.session_state[key] = training_service.LTX23TrainingConfig().model_dump()
        else:
            st.session_state[key] = training_service.TrainingConfig().model_dump()
    return st.session_state[key]


def _fork_form_state(run_id: str) -> dict:
    """What the branch form has been filled in with, outside any widget's own state.

    Streamlit discards a keyed widget's state on any rerun where the widget is not
    rendered, and the branch form now lives behind the mode selector — so stepping over
    to the Monitor and back used to reset every tier and weight that had been set, which
    on a 200-image dataset is a lot of work to lose silently. Widgets are seeded from
    this dict and write their value straight back into it, the same shape
    `_launch_config_state` gives the new-run form.

    `rows` is keyed by sample_id rather than by position, so it survives the sample list
    changing underneath it (an image excluded in Curate, a re-import) — an unknown id is
    simply dropped and a new one picks up the defaults.
    """
    key = f"fork_form_{run_id}"
    if key not in st.session_state:
        st.session_state[key] = {
            "label": "",
            "weights": {"priority": 1.5, "good": 1.0, "bad": 0.5},
            "rows": {},
            "total_steps": None,
            "save_every": None,
        }
    return st.session_state[key]


def set_branch_tiers(run_id: str, tiers: dict[str, str]) -> int:
    """Put these samples in a tier on the branch form, ahead of the next fork.

    Used by the Metrics page to carry images the trainer could not fit over to the
    branch form as `bad`, which trains them at the lower weight. Writes into the form's
    own state and drops the per-card widget keys, because a keyed widget that has
    already been drawn would otherwise keep showing the tier it had.
    """
    rows = _fork_form_state(run_id)["rows"]
    for sample_id, tier in tiers.items():
        row = rows.setdefault(sample_id, {"include": True, "tier": "good"})
        row["tier"] = tier
        for key in [k for k in st.session_state if str(k).startswith(f"fork_tier_{sample_id}_v")]:
            del st.session_state[key]
    return len(tiers)


def _field_key(run_id: str, name: str, target_model: str = "krea2") -> str:
    version = st.session_state.get(f"train_launch_field_version_{run_id}_{target_model}", 0)
    return f"train_field_{name}_{target_model}_v{version}"


def _json_key(run_id: str, target_model: str = "krea2") -> str:
    version = st.session_state.get(f"train_launch_json_version_{run_id}_{target_model}", 0)
    return f"train_json_{target_model}_v{version}"


def _bump(key: str) -> None:
    st.session_state[key] = st.session_state.get(key, 0) + 1


def _sync_fields_to_json(run_id: str, target_model: str = "krea2") -> None:
    """on_change callback for every field widget: fold its new value into the
    canonical config and force the JSON tab's textarea to remount with it."""
    config = _launch_config_state(run_id, target_model)
    model_cls = (
        training_service.LTX23TrainingConfig
        if target_model == "ltx23"
        else training_service.TrainingConfig
    )
    for name in model_cls.model_fields:
        widget_key = _field_key(run_id, name, target_model)
        if widget_key in st.session_state:
            config[name] = st.session_state[widget_key]
    _bump(f"train_launch_json_version_{run_id}_{target_model}")
    st.session_state[f"train_launch_json_error_{run_id}_{target_model}"] = None


def _sync_json_to_fields(run_id: str, target_model: str, widget_key: str) -> None:
    """on_change callback for the JSON textarea: parse, validate, merge, and force
    the field widgets to remount with the result — or leave everything untouched
    and surface an error if the pasted text doesn't parse/validate.

    `widget_key` is the key the textarea was *rendered* with. It cannot be recomputed
    here: when a field widget changes in the same interaction, its callback runs first
    and bumps the JSON version, so `_json_key()` would name a textarea that has not
    been rendered yet and the lookup would raise KeyError. A key that is gone means
    the widget was already remounted, so there is nothing to merge."""
    if widget_key not in st.session_state:
        return
    raw = st.session_state[widget_key]
    error_key = f"train_launch_json_error_{run_id}_{target_model}"
    try:
        overrides = json.loads(raw)
        if not isinstance(overrides, dict):
            raise ValueError("Blueprint must be a JSON object of field: value pairs.")
        config = _launch_config_state(run_id, target_model)
        new_config, extra_keys = training_service.merge_training_config_overrides(
            config, overrides, target_model
        )
    except (json.JSONDecodeError, ValueError, ValidationError) as exc:
        st.session_state[error_key] = f"Invalid JSON blueprint: {exc}"
        return
    config.update(new_config)
    st.session_state[error_key] = (
        f"Ignored unknown field(s): {', '.join(extra_keys)}" if extra_keys else None
    )
    _bump(f"train_launch_field_version_{run_id}_{target_model}")


_KREA2_PRESETS: dict[str, dict[str, object]] = {
    "1. Máxima Calidad (1024×1024)": {
        "target_area": 1024 * 1024,
        "total_steps": 1500,
        "lr": 1.0e-4,
        "lora_rank": 48,
        "lora_alpha": 48,
        "batch_size": 1,
        "grad_accum_steps": 1,
        "save_every": 250,
        "warmup_steps": 60,
        "warmup_units": "micro_steps",
        "lr_scheduler": "cosine",
        "min_lr_ratio": 0.1,
        "timestep_sampling": "sigmoid",
        "timestep_weighting": "none",
        "content_or_style": "balanced",
        "sampler": "epoch",
        "lora_dtype": "fp32",
        "lora_target": "all",
        "optimizer": "adamw8bit_paged",
        "optimizer_eps": 1e-8,
        "optimizer_betas": [0.9, 0.999],
        "loraplus_lr_ratio": 2.0,
        "high_precision_targets": True,
        "dop_weight": 0.0,
        "use_ema": False,
        "ema_device": "cpu",
        "gradient_checkpointing": True,
        "gradient_checkpointing_interval": 1,
        "activation_offload": True,
        "compile_transformer": True,
    },
    "2. Balance Calidad / Tiempo (768×768 Turbo)": {
        "target_area": 768 * 768,
        "total_steps": 1250,
        "lr": 1.5e-4,
        "lora_rank": 48,
        "lora_alpha": 48,
        "batch_size": 1,
        "grad_accum_steps": 1,
        "save_every": 250,
        "warmup_steps": 60,
        "warmup_units": "micro_steps",
        "lr_scheduler": "cosine",
        "min_lr_ratio": 0.1,
        "timestep_sampling": "sigmoid",
        "timestep_weighting": "none",
        "content_or_style": "balanced",
        "sampler": "epoch",
        "lora_dtype": "fp32",
        "lora_target": "attn+ff",
        "optimizer": "adamw8bit",
        "optimizer_eps": 1e-8,
        "optimizer_betas": [0.9, 0.999],
        "loraplus_lr_ratio": 3.0,
        "high_precision_targets": True,
        "dop_weight": 0.0,
        "use_ema": False,
        "ema_device": "cpu",
        "gradient_checkpointing": True,
        "gradient_checkpointing_interval": 1,
        "activation_offload": False,
        "compile_transformer": True,
    },
    "3. Rápido (512×512)": {
        # Same hyperparameters as the 768 preset on purpose: the point of this one is to
        # compare resolution and nothing else. Measured on the 4070 Ti at 512^2 with no
        # offload at all (8.6 GB peak at rank 8), so it stays off here.
        "target_area": 512 * 512,
        "total_steps": 1250,
        "lr": 1.5e-4,
        "lora_rank": 48,
        "lora_alpha": 48,
        "batch_size": 1,
        "grad_accum_steps": 1,
        "save_every": 250,
        "warmup_steps": 60,
        "warmup_units": "micro_steps",
        "lr_scheduler": "cosine",
        "min_lr_ratio": 0.1,
        "timestep_sampling": "sigmoid",
        "timestep_weighting": "none",
        "content_or_style": "balanced",
        "sampler": "epoch",
        "lora_dtype": "fp32",
        "lora_target": "attn+ff",
        "optimizer": "adamw8bit",
        "optimizer_eps": 1e-8,
        "optimizer_betas": [0.9, 0.999],
        "loraplus_lr_ratio": 3.0,
        "high_precision_targets": True,
        "dop_weight": 0.0,
        "use_ema": False,
        "ema_device": "cpu",
        "gradient_checkpointing": True,
        "gradient_checkpointing_interval": 1,
        "activation_offload": False,
        "compile_transformer": True,
    },
}


def _warn_if_recache_needed(dataset_name: str, config: dict, target_model: str) -> None:
    """Say so when the chosen resolution is not the one the dataset's cache was built at.

    The cache lives in one folder per dataset, so a different resolution rebuilds it in
    place — minutes of VAE encoding, and the previous resolution's cache is gone. Only a
    *known* mismatch warns: a cache from before the manifest recorded its resolution is
    left alone rather than guessed at.
    """
    model: training_service.ModelArch = "ltx23" if target_model == "ltx23" else "krea2"
    cached = training_service.cached_target_area(dataset_name, model)
    wanted = int(config.get("target_area", 512 * 512 if model == "ltx23" else 1024 * 1024))
    if cached is None or cached == wanted:
        return
    side = lambda area: f"{int(area ** 0.5)}²"  # noqa: E731
    st.info(
        f"This dataset's cache was built at {side(cached)}; training at {side(wanted)} "
        "will rebuild it first (a few minutes) and replace it. To keep both, use a "
        "different dataset name.",
        icon=":material/cached:",
    )


# LTX 2.3 presets. Only the keys that differ between them are set, so applying one never
# resets what the operator tuned elsewhere on the form.
_LTX23_PRESETS: dict[str, dict[str, object]] = {
    "1. Anterior (512², 900 actualizaciones)": {
        "target_area": 512 * 512,
        "total_steps": 3600,
        "grad_accum_steps": 4,
        "lr_schedule": "cosine",
        "warmup_steps": 100,
        "save_every": 200,
    },
    "2. Prueba identidad (768², 2000 actualizaciones)": {
        # Lightricks' t2v_lora.yaml trains 2000 optimizer steps at grad accumulation 1 on a
        # 768x512 bucket; our 512^2 cache left a face only a few latent cells wide (the VAE
        # downsamples 32x). 768^2 first: 1024^2 has not been measured on 12 GB. Rank, LR,
        # targets and NF4 base stay as before so that a change in likeness can be put down
        # to resolution and update count.
        "target_area": 768 * 768,
        "total_steps": 2000,
        "grad_accum_steps": 1,
        "lr_schedule": "constant_with_warmup",
        "warmup_steps": 100,
        "save_every": 250,
    },
}


def _apply_ltx23_preset(run_id: str, target_model: str) -> None:
    """Apply the selected LTX 2.3 preset into session config and remount all form/JSON widgets."""
    preset = _LTX23_PRESETS.get(str(st.session_state.get(f"ltx23_preset_select_{run_id}")))
    if not preset:
        return
    config = _launch_config_state(run_id, target_model)
    config.update(preset)
    st.session_state[f"train_launch_json_error_{run_id}_{target_model}"] = None
    _bump(f"train_launch_field_version_{run_id}_{target_model}")
    _bump(f"train_launch_json_version_{run_id}_{target_model}")


def _apply_krea2_preset(run_id: str, target_model: str) -> None:
    """Apply the selected Krea 2 preset into session config and remount all form/JSON widgets."""
    preset_name = st.session_state.get(f"krea2_preset_select_{run_id}")
    preset = _KREA2_PRESETS.get(str(preset_name))
    if not preset:
        return
    config = _launch_config_state(run_id, target_model)
    config.update(preset)
    st.session_state[f"train_launch_json_error_{run_id}_{target_model}"] = None
    _bump(f"train_launch_field_version_{run_id}_{target_model}")
    _bump(f"train_launch_json_version_{run_id}_{target_model}")


MODE_NEW = "New training"
MODE_RESUME = "Resume"
MODE_BRANCH = "Branch"
MODE_MONITOR = "Monitor"
_MODES = (MODE_NEW, MODE_RESUME, MODE_BRANCH, MODE_MONITOR)
_MODE_ICONS = {
    MODE_NEW: ":material/play_arrow:",
    MODE_RESUME: ":material/fast_forward:",
    MODE_BRANCH: ":material/call_split:",
    MODE_MONITOR: ":material/monitoring:",
}


_BUSY_HELP = (
    "The GPU is already running a job. Wait for it to finish (see Monitor) — you can "
    "keep configuring this launch in the meantime."
)


def _mode_key(run_id: str) -> str:
    # Per dataset: a mode chosen on one dataset should not carry over to another where
    # it may not apply (no checkpoints, no runs to monitor).
    return f"train_mode_{run_id}"


def _pending_mode_key(run_id: str) -> str:
    return f"train_mode_pending_{run_id}"


def _go_to_monitor(run_id: str) -> None:
    """Hand off to the Monitor after a launch, then rerun.

    Explicit because the mode selector is keyed: without this the operator would be left
    looking at the form they just submitted. The old page switched by accident, since
    render() checked the newest run's status before drawing anything.

    The switch is staged rather than written straight to the widget's key: the launch
    buttons fire *after* the segmented control has been instantiated this run, and
    Streamlit refuses to modify a widget's state once that has happened. The selector
    consumes this on the next run, before drawing itself.
    """
    st.session_state[_pending_mode_key(run_id)] = MODE_MONITOR
    st.rerun()


def render() -> None:
    """Four independent flows, one visible at a time.

    They are alternatives, not steps, and rendering them stacked (as this page did)
    reads as a sequence. Only the selected one's body executes, which also keeps the
    branch form's per-image data_editor from being built while someone is editing
    hyperparameters.
    """
    run = state.require_active_run()
    if run is None:
        return

    with _db() as conn:
        train_runs = [
            r for r in training_repo.list_training_runs(conn, dataset_run_id=run.run_id)
            if r.kind == "train"
        ]
        fork_points = training_service.find_fork_points(conn, dataset_run_id=run.run_id)
    # Resume only ever applies to a run's own restorable state; the weights-only points
    # find_fork_points adds are forkable but not resumable, so they are filtered out
    # here rather than offered and then refused.
    resume_points = [p for p in fork_points if p.kind == "exact"]
    active = state.active_training_run()

    _render_status_strip(train_runs, active)
    gpu_panel.render(hub_pids=[active.pid] if active is not None else [])
    mode = _render_mode_selector(run, active)

    # The Monitor is resolved before the launch preconditions: an unavailable runtime, a
    # missing export or a stale trigger word are all reasons not to *launch*, none of
    # them a reason to be unable to read the log of what already ran.
    if mode == MODE_MONITOR:
        _render_monitor(run, train_runs)
        return

    if _render_launch_blocker(run):
        return

    busy = active is not None
    if mode == MODE_RESUME:
        _render_resume_form(run, resume_points, busy=busy)
    elif mode == MODE_BRANCH:
        _render_fork_form(run, fork_points, busy=busy)
    else:
        _render_new_run_form(run, busy=busy, train_runs=train_runs)


def _render_status_strip(
    train_runs: list[training_repo.TrainingRun],
    active: training_repo.TrainingRun | None,
) -> None:
    """The one line that stays visible in every mode: what the GPU is doing."""
    if active is not None:
        where = "this dataset" if any(
            r.training_run_id == active.training_run_id for r in train_runs
        ) else "another dataset"
        col1, col2 = st.columns([4, 1])
        with col1:
            st.warning(
                f":material/bolt: GPU busy — a **{active.kind}** job for {where} has been "
                f"running since {active.started_at:%Y-%m-%d %H:%M}. Launching is disabled "
                f"until it finishes.",
            )
        with col2:
            if st.button("Stop & Release GPU", type="secondary", icon=":material/stop:", key="stop_active_gpu_run"):
                with _db() as conn:
                    training_service.stop_training(conn, active.training_run_id)
                st.rerun()
        return
    if train_runs:
        latest = train_runs[0]  # newest first
        _render_last_run_card(latest)


def _render_last_run_card(latest: training_repo.TrainingRun) -> None:
    """What the previous training left behind, folded away: it is a result, not a setting.

    Sits above the launch form, so open by default it pushed every setting down by a
    selector and a download row before the operator had decided to download anything.
    """
    icon = {"completed": ":material/check_circle:", "failed": ":material/error:",
            "stopped": ":material/stop_circle:"}.get(latest.status, ":material/history:")
    when = f" · {latest.finished_at:%d %b %H:%M}" if latest.finished_at else ""
    steps = f" · {latest.steps_executed:,} pasos" if latest.steps_executed else ""
    with st.expander(f"Último entrenamiento · {latest.status}{when}{steps}", icon=icon):
        if latest.status != "completed":
            if latest.error_message:
                st.caption(f":material/warning: {latest.error_message}")
            return
        _, latest_loras = _list_run_loras(latest)
        if not latest_loras:
            st.caption("No hay archivos .safetensors para descargar.")
            return
        col_sel, col_btn = st.columns([3, 2], vertical_alignment="center")
        with col_sel:
            chosen = st.selectbox(
                "LoRA a descargar",
                latest_loras,
                index=0,
                format_func=_format_lora_option,
                key=f"header_lora_select_{latest.training_run_id}",
                label_visibility="collapsed",
            )
        with col_btn:
            if chosen is not None:
                _render_lora_download_control(
                    chosen.path,
                    key_prefix=f"header_lora_{latest.training_run_id}",
                    label="Descargar",
                )


def _render_mode_selector(
    run: IngestionRun, active: training_repo.TrainingRun | None
) -> str:
    """The four modes, always all four.

    Offering them unconditionally costs an explanation inside the empty ones, and buys a
    selector whose shape does not change under the operator — and a way to find out that
    branching exists before there is a checkpoint to branch from.
    """
    key = _mode_key(run.run_id)
    pending = st.session_state.pop(_pending_mode_key(run.run_id), None)
    if pending is not None:
        # Safe here, and only here: the widget has not been instantiated yet this run.
        st.session_state[key] = pending
    elif key not in st.session_state:
        # Only ever the *initial* mode; once the operator picks one it is theirs to keep.
        st.session_state[key] = MODE_MONITOR if active is not None else MODE_NEW

    mode = st.segmented_control(
        "Mode",
        _MODES,
        format_func=lambda name: f"{_MODE_ICONS[name]} {name}",
        key=key,
        # Without this the active option can be clicked off, leaving no mode selected
        # and the page showing a body nothing in the bar points at.
        required=True,
        label_visibility="collapsed",
    )
    return str(mode) if mode else MODE_NEW


def _render_launch_blocker(run: IngestionRun) -> bool:
    """Render whatever stops this dataset from being trained, if anything.

    Returns True when it rendered something and the caller must not draw a launch form.
    """
    try:
        training_runner.resolve_environment()
    except training_runner.TrainingUnavailable as exc:
        st.caption(f":material/info: {exc}")
        return True

    active_count = sum(1 for s in run.concept.samples if not s.is_excluded)
    if active_count == 0:
        st.warning(":material/warning: No hay imágenes activas en este dataset. Revisa el paso Curate para incluir al menos una imagen.")
        return True

    dataset_dir = training_service.dataset_dir_for(run.concept.concept_name)
    if not dataset_dir.is_dir() or not any(dataset_dir.iterdir()):
        # Auto-materialize active curated dataset on the fly
        export_service.export_active_samples(run, run.concept.concept_name)
        if run.concept.trigger_word:
            training_service.sync_dataset_captions_with_trigger_word(dataset_dir, run.concept.trigger_word)

    conflict = training_service.detect_dataset_version_conflict(run.concept.concept_name)
    dismissed_key = f"version_conflict_dismissed_{run.run_id}"
    if conflict is not None and not st.session_state.get(dismissed_key):
        _render_version_conflict_notice(conflict, dismissed_key)
        return True

    return False


def _render_version_conflict_notice(
    conflict: training_service.DatasetVersionConflict, dismissed_key: str
) -> None:
    """Block launching until the operator resolves a stale versioned trigger word.

    `{prefix}_v1` text surviving into `{prefix}_v2`'s captions almost always means
    the images/captions were copied forward from the older export rather than
    recaptured — training on them as-is would bake the wrong trigger word into the
    adapter, so this stops short of the hyperparameter form until it's addressed.
    """
    st.warning(
        f":material/warning: {conflict.affected_files} caption(s) in "
        f"**{conflict.current_name}** still say **{conflict.stale_trigger_word}** — "
        f"looks like this dataset was copied forward from an earlier version."
    )

    with st.container(horizontal=True):
        overwrite = st.button(
            f"Update captions to {conflict.current_name}", icon=":material/edit:"
        )
        increase = st.button(
            f"Update + suggest next version ({conflict.suggested_next_version})",
            icon=":material/add:",
        )
        ignore = st.button("Ignore, use captions as-is", icon=":material/close:")

    if overwrite or increase:
        dataset_dir = training_service.dataset_dir_for(conflict.current_name)
        updated = training_service.update_captions_in_dataset_dir(
            dataset_dir, conflict.stale_trigger_word, conflict.current_name
        )
        st.success(f"Updated {updated} caption(s) to {conflict.current_name}.")
        if increase:
            st.info(
                f"For your next import, name the dataset "
                f"**{conflict.suggested_next_version}** to keep following the sequence."
            )
        st.rerun()

    if ignore:
        st.session_state[dismissed_key] = True
        st.rerun()


# Pegada al borde inferior para que el botón de lanzar y el resumen de lo que se va a
# lanzar sigan visibles mientras se recorren los hiperparámetros.
_LAUNCH_BAR_CSS = """
<style>
[class*="st-key-launchbar_"] {
    position: sticky;
    bottom: 0.75rem;
    z-index: 90;
    padding: 0.6rem 0.9rem;
    border: 1px solid rgba(75, 158, 255, 0.55);
    border-radius: 12px;
    background: rgba(30, 41, 59, 0.94);
    backdrop-filter: blur(6px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
}
</style>
"""


def _estimate_run(train_runs: list[training_repo.TrainingRun], total_steps: int) -> str:
    """Expected wall-clock (and cost, if a rate is configured) from this dataset's own history.

    Seconds per step come from the five most recent completed runs' wall clock, the
    median of them, so one run on a different resolution does not drag the figure. It
    is deliberately an estimate of *this* dataset on *this* GPU: resolution and
    offload settings move it by a factor of two or more, which the range shows.
    """
    usable = [
        r for r in train_runs  # newest first
        if r.status == "completed" and r.duration_seconds and r.steps_executed and r.steps_executed >= 500
    ][:5]
    per_step = sorted(r.duration_seconds / r.steps_executed for r in usable)  # type: ignore[operator]
    if not per_step:
        return ""
    median = per_step[len(per_step) // 2]
    seconds = median * total_steps
    hours, minutes = divmod(int(seconds // 60), 60)
    basis = (
        "tu última corrida" if len(per_step) == 1
        else f"tus últimas {len(per_step)} corridas, rango {per_step[0]:.1f}–{per_step[-1]:.1f}"
    )
    text = f"Estimado ~{hours} h {minutes:02d} min ({median:.1f} s/paso según {basis})"
    rate = cost.gpu_hourly_rate()
    if rate is not None:
        text += f" · ~${cost.estimate_cost(seconds, rate)}"
    return text


def _render_new_run_form(
    run: IngestionRun,
    *,
    busy: bool,
    train_runs: list[training_repo.TrainingRun] | None = None,
) -> None:
    """Train this dataset from step 0, with every hyperparameter open to change.

    The only mode that collects the full set — resume and branch both pin them to the
    checkpoint they continue from, since a changed rank or alpha makes the saved adapter
    fail to load.
    """
    st.caption(
        "Starts from scratch on the exported dataset. Everything below is yours to set; "
        "the checkpoints it writes become the starting points offered by Resume and "
        "Branch."
    )

    arch_options = ["Krea 2 (Image DiT)", "LTX 2.3 (Spatio-Temporal DiT)"]
    with st.container(horizontal=True, vertical_alignment="center"):
        # No default, on purpose: a pre-selected model is what let a Krea 2 run start
        # when LTX 2.3 was meant. With `required=True` and no default the control starts
        # empty and, once something is picked, cannot be cleared again.
        model_choice = st.segmented_control(
            "Base Model Architecture",
            arch_options,
            default=None,
            required=True,
            format_func=lambda option: option.split(" (")[0],
            key=f"arch_choice_{run.run_id}",
            help="Selecciona el modelo base para el entrenamiento LoRA.",
            label_visibility="collapsed",
        )
        if model_choice is None:
            st.caption(":material/arrow_back: Elige la arquitectura base para continuar.")
        else:
            is_ltx = "LTX 2.3" in model_choice
            target_model: training_service.ModelArch = "ltx23" if is_ltx else "krea2"
            # Status check of local model weights in training_runtime or custom path.
            # One badge when all is well; the full explanation only when something is missing.
            model_status = check_model_status(target_model)
            if model_status.is_ready:
                st.badge(
                    f"{target_model.upper()} listo · {model_status.disk_size_gb:.1f} GB",
                    icon=":material/check_circle:",
                    color="green",
                    help=str(model_status.model_dir),
                )
            else:
                st.badge(f"{target_model.upper()} no encontrado", icon=":material/warning:", color="orange")

    if model_choice is None:
        # Nothing below makes sense for a model that has not been chosen, and the launch
        # button must not exist until it has.
        return

    if not model_status.is_ready:
        st.warning(
            f":material/warning: El modelo base **{target_model.upper()}** no se encontró en `{model_status.model_dir}`. "
            f"Faltan componentes: {', '.join(model_status.missing_items)}"
        )
        st.caption("💡 *Si ya tienes el modelo en otra ubicación (como un disco de backup), puedes configurar la ruta en **⚙️ Settings**.*")
        saved_token = get_saved_hf_token() or ""

        def _on_token_change() -> None:
            raw_t = st.session_state.get(f"hf_token_input_{target_model}_{run.run_id}", "").strip()
            if raw_t:
                save_hf_token(raw_t)

        with st.container():
            token_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
            with token_col:
                token_input = st.text_input(
                    "Hugging Face Token (HF_TOKEN)",
                    value=saved_token,
                    type="password",
                    key=f"hf_token_input_{target_model}_{run.run_id}",
                    on_change=_on_token_change,
                    help="Token de Hugging Face requerido para descargar los modelos base y checkpoints. Se guardará localmente fuera de git.",
                )
            with btn_col:
                if st.button("Descargar Modelo", icon=":material/download:", key=f"dl_btn_{target_model}_{run.run_id}"):
                    actual_token = token_input.strip() or saved_token
                    if not actual_token:
                        st.error("Se requiere un Hugging Face Token para iniciar la descarga.")
                    else:
                        with st.spinner(f"Descargando {target_model.upper()} a training_runtime... (puede tardar varios minutos)"):
                            try:
                                save_hf_token(actual_token)
                                download_model_prerequisites(target_model=target_model, hf_token=actual_token)
                                st.success("¡Modelo descargado y validado exitosamente!")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Error en la descarga: {exc}")

    config = _launch_config_state(run.run_id, target_model)

    dataset_dir = training_service.dataset_dir_for(run.concept.concept_name)
    detected_trigger = training_service.detect_dominant_trigger_word_in_dataset(dataset_dir)
    current_concept_trigger = run.concept.trigger_word or run.concept.concept_name
    initial_trigger = detected_trigger or current_concept_trigger

    trg_widget_key = _field_key(run.run_id, "trigger_word_input", target_model)
    ckpt_widget_key = _field_key(run.run_id, "checkpoint_name", target_model)

    if trg_widget_key not in st.session_state:
        st.session_state[trg_widget_key] = initial_trigger

    # Default checkpoint_name to trigger_word if not set or empty
    if not config.get("checkpoint_name"):
        config["checkpoint_name"] = initial_trigger
    if ckpt_widget_key not in st.session_state:
        st.session_state[ckpt_widget_key] = config["checkpoint_name"]

    def _on_trigger_change():
        new_trg = st.session_state.get(trg_widget_key, "").strip()
        if new_trg:
            # 1. Update captions on disk
            training_service.sync_dataset_captions_with_trigger_word(
                dataset_dir, new_trg, old_trigger_word=current_concept_trigger
            )
            # 2. Update SQLite database
            state.update_concept_trigger_word(run.run_id, new_trg)
            # 3. Automatically update checkpoint_name to match the new trigger word
            st.session_state[ckpt_widget_key] = new_trg
            config["checkpoint_name"] = new_trg
            _sync_fields_to_json(run.run_id, target_model)

    trg_col, ckpt_col = st.columns([1, 1], vertical_alignment="bottom")

    with trg_col:
        st.text_input(
            "🏷️ Trigger Word (Palabra Clave)",
            value=st.session_state.get(trg_widget_key, initial_trigger),
            key=trg_widget_key,
            on_change=_on_trigger_change,
            help=(
                "Palabra clave única que identifica al personaje. Se asigna automáticamente "
                "como '{trigger_word},' al inicio de cada archivo .txt del dataset."
            ),
        )

    active_trigger = st.session_state.get(trg_widget_key, initial_trigger).strip() or initial_trigger

    with ckpt_col:
        st.text_input(
            "💾 Checkpoint name",
            value=st.session_state.get(ckpt_widget_key, config.get("checkpoint_name") or active_trigger),
            key=ckpt_widget_key,
            on_change=_sync_fields_to_json, args=(run.run_id, target_model),
            help=(
                "Nombre base para los archivos .safetensors generados (ej: {nombre}_step_N.safetensors). "
                "Por defecto se iguala al Trigger Word para mantener orden y claridad."
            ),
        )

    active_count = sum(1 for s in run.concept.samples if not s.is_excluded)
    excluded_count = len(run.concept.samples) - active_count

    if st.button(
        "Reescribir .txt del dataset con este Trigger Word",
        icon=":material/sync:",
        type="tertiary",
        key=f"force_sync_txt_{run.run_id}",
    ):
        updated = training_service.sync_dataset_captions_with_trigger_word(
            dataset_dir, active_trigger, old_trigger_word=current_concept_trigger
        )
        state.update_concept_trigger_word(run.run_id, active_trigger)
        st.success(f"✓ {updated} archivo(s) .txt actualizados con '{active_trigger}, ' al inicio.")
        st.rerun()

    with _db() as conn:
        val_res = training_service.validate_trigger_word_uniqueness(
            conn, run.run_id, run.concept.concept_name, active_trigger
        )

    if not val_res.is_valid:
        col_err, col_fix = st.columns([3, 2], vertical_alignment="center")
        with col_err:
            st.error(f":material/block: **Conflicto en Trigger Word:** {val_res.conflict_reason}")
        with col_fix:
            if val_res.suggested_unique:
                if st.button(
                    f"✨ Cambiar a '{val_res.suggested_unique}' (Único)",
                    icon=":material/auto_fix_high:",
                    key=f"use_sugg_trg_{run.run_id}",
                ):
                    new_trg = val_res.suggested_unique
                    training_service.sync_dataset_captions_with_trigger_word(
                        dataset_dir, new_trg, old_trigger_word=current_concept_trigger
                    )
                    state.update_concept_trigger_word(run.run_id, new_trg)
                    config["checkpoint_name"] = new_trg
                    _bump(f"train_launch_field_version_{run.run_id}_{target_model}")
                    _bump(f"train_launch_json_version_{run.run_id}_{target_model}")
                    st.rerun()

    if not is_ltx:
        _preset_names = list(_KREA2_PRESETS)
        st.selectbox(
            "🎛️ Plantilla de configuración (RTX 4070 Ti 12 GB)",
            _preset_names,
            key=f"krea2_preset_select_{run.run_id}",
            on_change=_apply_krea2_preset,
            args=(run.run_id, target_model),
            help=(
                "Cambia automáticamente los hiperparámetros entre Máxima Calidad (1024×1024, "
                "comprobado en av_bd), Balance Calidad/Tiempo (768×768 Turbo, ~60% más rápido) "
                "y Rápido (512×512, mismos hiperparámetros que el de 768 para poder comparar "
                "solo la resolución)."
            ),
        )

    else:
        st.selectbox(
            "🎛️ Plantilla LTX 2.3",
            list(_LTX23_PRESETS),
            index=None,
            placeholder="Elegir plantilla…",
            key=f"ltx23_preset_select_{run.run_id}",
            on_change=_apply_ltx23_preset,
            args=(run.run_id, target_model),
            help=(
                "Anterior reproduce el último run (512², 3600 micro-pasos con acumulación 4). "
                "Prueba identidad sube a 768² y a 2000 actualizaciones reales, como el trainer "
                "oficial; rank, LR y módulos no cambian, para comparar solo esas dos cosas."
            ),
        )

    form_tab, json_tab = st.tabs(["Form", "JSON"])

    with form_tab:
        with st.container(horizontal=True):
            st.number_input(
                "Total steps", min_value=1, step=100,
                value=config["total_steps"], key=_field_key(run.run_id, "total_steps", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Número total de micro-pasos de entrenamiento. Las actualizaciones "
                    "reales del modelo son total_steps / grad_accum_steps. Más pasos = "
                    "más tiempo de aprendizaje pero más riesgo de sobreajuste en "
                    "datasets pequeños."
                ),
            )
            st.number_input(
                "Learning rate", min_value=0.0, step=1e-5, format="%.6f",
                value=config["lr"], key=_field_key(run.run_id, "lr", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Tasa de aprendizaje máxima, alcanzada tras el warmup y luego "
                    "decaída según el scheduler. Más alta aprende más rápido pero "
                    "puede volverse inestable; más baja es más lenta pero más estable."
                ),
            )
            st.number_input(
                "LoRA rank", min_value=1, step=1,
                value=config["lora_rank"], key=_field_key(run.run_id, "lora_rank", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Capacidad del adaptador LoRA. Rank bajo (4-8) es rápido, liviano "
                    "y menos propenso a sobreajuste en datasets chicos; rank alto "
                    "(32-64+) captura transformaciones más complejas pero usa más "
                    "VRAM y sobreajusta más fácil."
                ),
            )
            st.number_input(
                "LoRA alpha", min_value=1, step=1,
                value=config["lora_alpha"], key=_field_key(run.run_id, "lora_alpha", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Junto con el rank define la escala (alpha/rank) con la que el "
                    "adaptador se aplica al modelo base. Subir alpha sin subir el "
                    "rank intensifica cuánto 'jala' el adaptador — útil para que el "
                    "estilo domine, pero si se exagera degrada la coherencia general. "
                    "Convención habitual: alpha ≈ 2×rank."
                ),
            )

        with st.container(horizontal=True):
            st.number_input(
                "Batch size", min_value=1, step=1,
                value=config["batch_size"], key=_field_key(run.run_id, "batch_size", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Imágenes procesadas juntas por micro-paso. Más alto da un "
                    "gradiente más estable pero usa más VRAM; en GPUs limitadas se "
                    "deja en 1 y se compensa con grad_accum_steps."
                ),
            )
            st.number_input(
                "Grad accumulation steps", min_value=1, step=1,
                value=config["grad_accum_steps"], key=_field_key(run.run_id, "grad_accum_steps", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Micro-pasos acumulados antes de cada actualización real del "
                    "optimizador. Subirlo simula un batch más grande sin más VRAM, "
                    "pero cada actualización tarda más en llegar."
                ),
            )
            st.number_input(
                "Save every", min_value=1, step=25 if target_model == "krea2" else 100,
                value=config["save_every"], key=_field_key(run.run_id, "save_every", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Frecuencia (en micro-pasos) con la que se escribe un checkpoint "
                    "periódico ({nombre}_step_N.safetensors) y se refresca el estado "
                    "reanudable. Checkpoints más frecuentes dan más puntos de rollback "
                    "pero usan más disco."
                ),
            )
            st.number_input(
                "Seed", min_value=0, step=1,
                value=config["seed"], key=_field_key(run.run_id, "seed", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help="Semilla para reproducibilidad de muestreo y shuffle del dataset.",
            )

        if not is_ltx:
            with st.container(horizontal=True):
                st.number_input(
                    "Warmup steps", min_value=0, step=10,
                    value=config["warmup_steps"], key=_field_key(run.run_id, "warmup_steps", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help=(
                        "Pasos iniciales donde la tasa de aprendizaje sube "
                        "gradualmente desde 0 hasta lr."
                    ),
                )
                _wu_opts = ["micro_steps", "updates", "ratio"]
                _wu_val = config.get("warmup_units", "micro_steps")
                st.selectbox(
                    "Warmup units", _wu_opts,
                    index=_wu_opts.index(_wu_val) if _wu_val in _wu_opts else 0,
                    key=_field_key(run.run_id, "warmup_units", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Unidades de warmup_steps ('micro_steps' evita que el warmup consuma 4x pasos con grad_accum=4).",
                )
                st.selectbox(
                    "LR scheduler", ["cosine", "constant", "linear", "cosine_with_restarts", "step"],
                    index=["cosine", "constant", "linear", "cosine_with_restarts", "step"].index(
                        config["lr_scheduler"]
                    ),
                    key=_field_key(run.run_id, "lr_scheduler", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Curva de decaimiento del learning rate tras el warmup.",
                )
                if config["lr_scheduler"] == "cosine_with_restarts":
                    st.number_input(
                        "LR restarts", min_value=1, step=1,
                        value=config["lr_num_cycles"], key=_field_key(run.run_id, "lr_num_cycles", target_model),
                        on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                        help="Cantidad de ciclos con cosine_with_restarts.",
                    )
                _ts_krea_opts = ["sigmoid", "krea2_shift", "logit_normal"]
                _ts_krea_val = config.get("timestep_sampling", "sigmoid")
                st.selectbox(
                    "Timestep sampling", _ts_krea_opts,
                    index=_ts_krea_opts.index(_ts_krea_val) if _ts_krea_val in _ts_krea_opts else 0,
                    key=_field_key(run.run_id, "timestep_sampling", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="'sigmoid' (ai-toolkit) centra el muestreo en sigma=0.50 sin doble shift a 1024×1024; 'krea2_shift' desplaza hacia ruido alto.",
                )
                st.selectbox(
                    "Timestep weighting", ["none", "bell", "half_bell"],
                    index=["none", "bell", "half_bell"].index(config["timestep_weighting"]),
                    key=_field_key(run.run_id, "timestep_weighting", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Ponderación de la pérdida según el nivel de ruido ('bell' evita artefactos en sigma extremos).",
                )

            with st.container(horizontal=True):
                _smp_opts = ["epoch", "legacy"]
                _smp_val = config.get("sampler", "epoch")
                st.selectbox(
                    "Dataset sampler", _smp_opts,
                    index=_smp_opts.index(_smp_val) if _smp_val in _smp_opts else 0,
                    key=_field_key(run.run_id, "sampler", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="'epoch' garantiza que cada imagen se entrene 1 vez por época sin sesgo por tamaño de bucket.",
                )
                _dt_opts = ["fp32", "bf16"]
                _dt_val = config.get("lora_dtype", "fp32")
                st.selectbox(
                    "LoRA master dtype", _dt_opts,
                    index=_dt_opts.index(_dt_val) if _dt_val in _dt_opts else 0,
                    key=_field_key(run.run_id, "lora_dtype", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="'fp32' evita que las actualizaciones finas del final del entrenamiento se pierdan por redondeo en bf16.",
                )
                _tgt_opts = ["all", "attn+ff", "attn"]
                _tgt_val = config.get("lora_target", "all")
                st.selectbox(
                    "LoRA target layers", _tgt_opts,
                    index=_tgt_opts.index(_tgt_val) if _tgt_val in _tgt_opts else 0,
                    key=_field_key(run.run_id, "lora_target", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Capas objetivo del adaptador LoRA ('all' incluye text_fusion; 'attn+ff' solo bloques de imagen).",
                )
                _cos_opts = ["balanced", "content", "style"]
                _cos_val = config.get("content_or_style", "balanced")
                st.selectbox(
                    "Content or style skew", _cos_opts,
                    index=_cos_opts.index(_cos_val) if _cos_val in _cos_opts else 0,
                    key=_field_key(run.run_id, "content_or_style", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Sesgo de muestreo de sigma ('balanced' recomendado para identidad facial; 'content' usa u³ y concentra en sigma<0.2 perdiendo rasgos fisionómicos).",
                )

            with st.container(horizontal=True):
                st.number_input(
                    "Noise offset", min_value=0.0, step=0.01, format="%.3f",
                    value=config["noise_offset"], key=_field_key(run.run_id, "noise_offset", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Offset de ruido (0.0 recomendado para rectified flow).",
                )
                st.number_input(
                    "Caption dropout rate", min_value=0.0, max_value=1.0, step=0.01, format="%.2f",
                    value=config["caption_dropout_rate"],
                    key=_field_key(run.run_id, "caption_dropout_rate", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Probabilidad de usar prompt vacío en vez del caption.",
                )
                st.number_input(
                    "DOP weight", min_value=0.0, max_value=2.0, step=0.05, format="%.2f",
                    value=float(config.get("dop_weight", 0.25)),
                    key=_field_key(run.run_id, "dop_weight", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Differential Output Preservation (ai-toolkit): preserva el modelo base en prompts sin trigger durante caption dropout.",
                )
                st.checkbox(
                    "High precision targets (FP32)",
                    value=bool(config.get("high_precision_targets", True)),
                    key=_field_key(run.run_id, "high_precision_targets", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Calcula el target de velocidad (noise - base) en FP32 para evitar banding/artefactos.",
                )
                st.checkbox(
                    "Use EMA",
                    value=bool(config.get("use_ema", True)),
                    key=_field_key(run.run_id, "use_ema", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Media móvil exponencial de los pesos LoRA (ejecutada en GPU con kernels vectorizados).",
                )

            _warn_if_recache_needed(run.concept.concept_name, config, target_model)
            with st.container(horizontal=True):
                _res_opts = [1024 * 1024, 768 * 768, 512 * 512]
                _res_labels = {
                    1024 * 1024: "1024×1024 (Máximo detalle)",
                    768 * 768: "768×768 (Seguro 12 GB VRAM)",
                    512 * 512: "512×512 (Rápido, menos detalle fino)",
                }
                _res_val = int(config.get("target_area", 1024 * 1024))
                st.selectbox(
                    "Training resolution", _res_opts,
                    index=_res_opts.index(_res_val) if _res_val in _res_opts else 0,
                    format_func=lambda area: _res_labels[area],
                    key=_field_key(run.run_id, "target_area", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Resolución del pre-caché VAE y del entrenamiento. 1024×1024 usa adamw8bit_paged + EMA en CPU para ajustarse a 12 GB.",
                )
                _opt_opts = ["adamw8bit_paged", "adamw8bit", "muon", "adamw_fused", "adamw"]
                _opt_val = config.get("optimizer", "adamw8bit_paged")
                st.selectbox(
                    "Optimizer", _opt_opts,
                    index=_opt_opts.index(_opt_val) if _opt_val in _opt_opts else 0,
                    key=_field_key(run.run_id, "optimizer", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="A 1024×1024 (rank 48 = 176M params) usa 'adamw8bit_paged' para paginar los ~360 MB de estado a tus 64 GB de RAM y evitar OOM en 12 GB; usa 'adamw8bit' o 'muon' a 768×768.",
                )
                st.number_input(
                    "LoRA+ LR ratio", min_value=1.0, max_value=32.0, step=1.0, format="%.1f",
                    value=float(config.get("loraplus_lr_ratio", 4.0)),
                    key=_field_key(run.run_id, "loraplus_lr_ratio", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Multiplica el LR de lora_B (LoRA+). 4.0 acelera la convergencia sin costo extra de VRAM.",
                )
                st.number_input(
                    "Grad checkpointing interval", min_value=1, max_value=28, step=1,
                    value=int(config.get("gradient_checkpointing_interval", 1)),
                    key=_field_key(run.run_id, "gradient_checkpointing_interval", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="1 = recalcula todos los bloques (menos VRAM). 2+ salta bloques: más rápido, más VRAM. RTX 4070 Ti (12 GB): a 768px+ con 2 no cabe; usa 1. Con Activation offload + compile, solo 1 (2+ falla en el backward).",
                )
                st.checkbox(
                    "Activation offload (CPU)",
                    value=bool(config.get("activation_offload", True)),
                    key=_field_key(run.run_id, "activation_offload", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Descarga a RAM las activaciones retenidas por gradient checkpointing (~1.4 GB menos VRAM). Indispensable para 1024×1024 en RTX 4070 Ti (12 GB).",
                )
                st.checkbox(
                    "Compile transformer (torch.compile)",
                    value=bool(config.get("compile_transformer", True)),
                    key=_field_key(run.run_id, "compile_transformer", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Fusiona kernels de bloques y adaptadores LoRA con torch.compile(dynamic=True). Añade ~45s al primer paso pero acelera entrenamientos largos.",
                )

            if config["noise_offset"] > 0:
                st.caption(
                    ":material/warning: noise_offset is discouraged under rectified flow "
                    "(Krea2's own math_ops.py docstring) — usually leave at 0 for this model."
                )
        else:
            _warn_if_recache_needed(run.concept.concept_name, config, target_model)
            _ltx_res_opts = [1024 * 1024, 768 * 768, 512 * 512]
            _ltx_res_labels = {
                1024 * 1024: "1024×1024 (detalle de rostro)",
                768 * 768: "768×768",
                512 * 512: "512×512 (rápido, poco detalle fino)",
            }
            _ltx_res_val = int(config.get("target_area", 512 * 512))
            st.selectbox(
                "Training resolution", _ltx_res_opts,
                index=_ltx_res_opts.index(_ltx_res_val) if _ltx_res_val in _ltx_res_opts else 2,
                format_func=lambda area: _ltx_res_labels[area],
                key=_field_key(run.run_id, "target_area", target_model),
                on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                help=(
                    "Resolución del pre-caché VAE. El VAE de LTX reduce 32×: a 512² una cara "
                    "de un cuarto del encuadre ocupa unas 4×4 celdas latentes. Cambiarla rehace "
                    "los latentes del dataset antes de entrenar."
                ),
            )
            with st.container(horizontal=True):
                st.number_input(
                    "Warmup steps", min_value=0, step=10,
                    value=config["warmup_steps"], key=_field_key(run.run_id, "warmup_steps", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Pasos iniciales de calentamiento del LR.",
                )
                _sched_options = ["constant_with_warmup", "cosine"]
                _curr_sched = config.get("lr_schedule", "cosine")
                _sched_idx = _sched_options.index(_curr_sched) if _curr_sched in _sched_options else 1
                st.selectbox(
                    "LR Schedule", options=_sched_options,
                    index=_sched_idx, key=_field_key(run.run_id, "lr_schedule", target_model),
                    format_func=lambda x: "Constant with Warmup (Ostris/DiT standard)" if x == "constant_with_warmup" else "Cosine Decay",
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Constant with Warmup mantiene el LR activo para no frenar el aprendizaje de identidad.",
                )
                st.number_input(
                    "Min LR ratio", min_value=0.0, max_value=1.0, step=0.05, format="%.2f",
                    value=config["min_lr_ratio"], key=_field_key(run.run_id, "min_lr_ratio", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Ratio mínimo de decaimiento del learning rate.",
                )
                st.number_input(
                    "Weight decay", min_value=0.0, step=0.01, format="%.4f",
                    value=config["weight_decay"], key=_field_key(run.run_id, "weight_decay", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Regularización L2 para penalizar pesos grandes.",
                )
                st.number_input(
                    "Max grad norm", min_value=0.0, step=0.1, format="%.2f",
                    value=config["max_grad_norm"], key=_field_key(run.run_id, "max_grad_norm", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Norma máxima de recorte de gradientes (gradient clipping).",
                )

            with st.container(horizontal=True):
                st.number_input(
                    "Frame rate", min_value=1.0, max_value=60.0, step=1.0,
                    value=config["frame_rate"], key=_field_key(run.run_id, "frame_rate", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Frecuencia de cuadros base del modelo de video.",
                )
                st.number_input(
                    "Max text tokens", min_value=64, max_value=1024, step=64,
                    value=config["max_text_tokens"], key=_field_key(run.run_id, "max_text_tokens", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Límite máximo de tokens de texto codificados.",
                )
                st.checkbox(
                    "LoRA only attention",
                    value=config["lora_only_attn"], key=_field_key(run.run_id, "lora_only_attn", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Aplica LoRA solo en capas de atención (excluye feedforward).",
                )
                st.checkbox(
                    "Cast frozen to BF16",
                    value=config["cast_frozen_bf16"], key=_field_key(run.run_id, "cast_frozen_bf16", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Convierte pesos congelados a bfloat16 para optimizar VRAM.",
                )

            st.markdown("##### Identity & Stability")
            with st.container(horizontal=True):
                _ts_options = ["shifted_logit_normal", "logit_normal", "uniform"]
                _curr_ts = config.get("timestep_sampling", "shifted_logit_normal")
                _ts_idx = _ts_options.index(_curr_ts) if _curr_ts in _ts_options else 0
                st.selectbox(
                    "Timestep Sampling", options=_ts_options,
                    index=_ts_idx, key=_field_key(run.run_id, "timestep_sampling", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Shifted Logit-Normal es el muestreo oficial de LTX: la media sube con el nº de tokens del video (más ruido en clips grandes). Logit-Normal centra sigma en 0.5.",
                )
                st.number_input(
                    "Timestep Shift", min_value=1.0, max_value=10.0, step=0.5, format="%.1f",
                    value=float(config.get("timestep_shift", 1.0)), key=_field_key(run.run_id, "timestep_shift", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Shift de flow-matching sobre sigma; solo aplica a Logit-Normal/Uniform (Shifted Logit-Normal lo ignora). 1.0 = neutral.",
                )
                st.number_input(
                    "Caption Dropout", min_value=0.0, max_value=1.0, step=0.05, format="%.2f",
                    value=config.get("caption_dropout_prob", 0.05), key=_field_key(run.run_id, "caption_dropout_prob", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Probabilidad de usar el prompt vacío para forzar la dependencia en el trigger word.",
                )
                st.checkbox(
                    "Min-SNR Weighting",
                    value=config.get("use_loss_weighting", False), key=_field_key(run.run_id, "use_loss_weighting", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Ponderación adaptativa de pérdida (desactivada por defecto para preservar campo de velocidad lineal en Flow Matching).",
                )
                st.checkbox(
                    "EMA Smoothing",
                    value=config.get("use_ema", True), key=_field_key(run.run_id, "use_ema", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Mantiene una media móvil exponencial para estabilizar el modelo en video.",
                )
                st.checkbox(
                    "DoRA",
                    value=config.get("use_dora", False), key=_field_key(run.run_id, "use_dora", target_model),
                    on_change=_sync_fields_to_json, args=(run.run_id, target_model),
                    help="Weight-Decomposed LoRA (DoRA).",
                )

    with json_tab:
        json_widget_key = _json_key(run.run_id, target_model)
        st.text_area(
            "Hyperparameter blueprint (JSON)",
            value=json.dumps(config, indent=2),
            key=json_widget_key,
            height=320,
            on_change=_sync_json_to_fields, args=(run.run_id, target_model, json_widget_key),
        )
        error = st.session_state.get(f"train_launch_json_error_{run.run_id}_{target_model}")
        if error:
            if error.startswith("Ignored unknown"):
                st.warning(error)
            else:
                st.error(error)

    start_disabled = busy or not model_status.is_ready or not val_res.is_valid
    start_help = (
        _BUSY_HELP if busy else (
            "Descarga el modelo base antes de iniciar el entrenamiento." if not model_status.is_ready else (
                f"No se puede iniciar: {val_res.conflict_reason}" if not val_res.is_valid else None
            )
        )
    )

    st.html(_LAUNCH_BAR_CSS)
    ckpt_name = str(st.session_state.get(ckpt_widget_key) or active_trigger)
    with st.container(key=f"launchbar_{run.run_id}"):
        summary_col, start_col = st.columns([5, 1.4], vertical_alignment="center")
        with summary_col:
            st.markdown(
                f"**{active_count}** imágenes"
                + (f" ({excluded_count} excluidas)" if excluded_count else "")
                + f" · trigger `{active_trigger}` · `{ckpt_name}_step_N.safetensors` · "
                f"**{target_model.upper()}** · **{int(config['total_steps']):,}** pasos"
            )
            estimate = _estimate_run(train_runs or [], int(config["total_steps"]))
            if estimate:
                st.caption(estimate)
        with start_col:
            start_clicked = st.button(
                "Start training", icon=":material/play_arrow:", type="primary",
                disabled=start_disabled, help=start_help, width="stretch",
                key=f"start_training_{run.run_id}",
            )

    if start_clicked:
        checkpoint_name = naming.slugify(config["checkpoint_name"] or "")
        if not checkpoint_name:
            st.error("El nombre del checkpoint es obligatorio.")
            return
        config["checkpoint_name"] = checkpoint_name
        try:
            if is_ltx:
                validated_config: training_service.TrainingConfig | training_service.LTX23TrainingConfig = training_service.LTX23TrainingConfig(**{
                    k: v for k, v in config.items() if k in training_service.LTX23TrainingConfig.model_fields
                })
            else:
                validated_config = training_service.TrainingConfig(**{
                    k: v for k, v in config.items() if k in training_service.TrainingConfig.model_fields
                })
        except ValidationError as exc:
            st.error(str(exc))
            return
        with st.spinner("Pre-caching dataset…"):
            with _db() as conn:
                try:
                    training_service.start_training(
                        conn,
                        dataset_run_id=run.run_id,
                        dataset_name=run.concept.concept_name,
                        trigger_word=active_trigger,
                        config=validated_config,
                        target_model=target_model,
                    )
                except (training_service.PrecacheFailed, ModelPrerequisitesMissingError) as exc:
                    st.error(str(exc))
                    return
        _go_to_monitor(run.run_id)


def _render_resume_form(
    run: IngestionRun, resume_points: list[training_service.ResumePoint], *, busy: bool
) -> None:
    """Offer to continue a previous run instead of starting over from step 0.

    Only `total_steps` is editable: the checkpoint's adapter was shaped by the
    original rank/alpha and would fail to load against different ones, so the
    rest of the hyperparameters are shown read-only rather than re-collected.
    """
    st.caption(
        "Picks a previous run back up where it stopped, in its own output directory — "
        "the optimizer, EMA, RNG and sampler position all restored, and its logs "
        "continued rather than replaced. To leave the original intact and vary the "
        "data instead, use Branch."
    )

    if not resume_points:
        st.info(
            "No checkpoint to resume from yet. Launch a run from **New training** — the "
            "first one lands after `save_every` micro-steps, and this list fills in from "
            "there."
        )
        return

    ckpt_col, trg_col = st.columns([3, 2], vertical_alignment="bottom")
    with ckpt_col:
        point = st.selectbox(
            "Checkpoint",
            resume_points,
            format_func=lambda p: (
                f"{_fork_lineage_label(p)} · step {p.step} of {p.total_steps} · "
                f"{p.status} · {p.started_at:%Y-%m-%d %H:%M}"
            ),
        )
    with trg_col:
        dataset_dir = training_service.dataset_dir_for(run.concept.concept_name)
        trigger_text = (
            (point.config.get("trigger_word") if point else None)
            or training_service.detect_dominant_trigger_word_in_dataset(dataset_dir)
            or run.concept.trigger_word
            or run.concept.concept_name
        )
        st.markdown(
            f"""
            <div style="background: rgba(168, 85, 247, 0.12); border: 1px solid rgba(168, 85, 247, 0.4); border-radius: 8px; padding: 6px 12px; margin-bottom: 2px;">
                <div style="font-size: {_FS_LABEL}; color: #cbd5e1; text-transform: uppercase; font-weight: 600; letter-spacing: 0.5px; display: flex; align-items: center; gap: 4px;">
                    🏷️ <span>Trigger Word / Palabra Clave</span>
                </div>
                <div style="font-size: {_FS_TRIGGER}; font-weight: 700; color: #c084fc; font-family: monospace; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                    {trigger_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if point is None:
        return

    st.caption(
        f"Resumes at step {point.step + 1} with the optimizer, EMA, RNG and sampler "
        f"position restored · rank {point.config.get('lora_rank')} · "
        f"alpha {point.config.get('lora_alpha')} · lr {point.config.get('lr')} · "
        f"batch {point.config.get('batch_size')} · {point.output_dir}"
    )

    with st.container(horizontal=True):
        total_steps = st.number_input(
            "Total steps",
            min_value=point.step + 1,
            value=max(point.total_steps, point.step + 1),
            step=100,
            key="resume_total_steps",
            help="Must exceed the checkpoint's step, or there is nothing left to train.",
        )
        resume_clicked = st.button(
            f"Resume from step {point.step}", icon=":material/fast_forward:",
            disabled=busy, help=_BUSY_HELP if busy else None,
        )

    if resume_clicked:
        with st.spinner("Pre-caching dataset…"):
            with _db() as conn:
                try:
                    training_service.resume_training(
                        conn,
                        dataset_run_id=run.run_id,
                        resume_point=point,
                        total_steps=int(total_steps),
                    )
                except (
                    training_service.PrecacheFailed,
                    training_service.ResumeUnavailable,
                ) as exc:
                    st.error(str(exc))
                    return
        _go_to_monitor(run.run_id)


_FORK_PINNED_LABELS = (
    "lr", "lora_rank", "lora_alpha", "seed", "batch_size", "grad_accum_steps",
    "lr_scheduler", "warmup_steps",
)


_FORK_TIER_ICONS = {
    "priority": ":material/star:",
    "good": ":material/check:",
    "bad": ":material/arrow_downward:",
}


def _render_fork_images(
    run: IngestionRun, samples: list[DatasetSample], rows: dict[str, dict]
) -> None:
    """Pick the branch's images from thumbnails, not from filenames.

    A grid rather than a table because the question here is visual — which of these
    forty pictures is the blurry one — and `st.data_editor` cannot open anything on
    click: it takes no `on_select` (only `st.dataframe` does, and that one is not
    editable). So this reuses `image_zoom.clickable_thumbnail`, the same click-to-modal
    the curation and quality grids use, and the branch is picked from the same view of
    the dataset that curating it produced.

    `sample=` is deliberately not passed: that would put the rotation controls in the
    modal, and rotating here would re-derive the pixels of the *parent* dataset from a
    form whose whole purpose is to leave the parent untouched. The modal stays
    read-only — zoom to 100% and nothing else.

    Writes each card's state straight into `rows` (see `_fork_form_state`), since the
    per-sample widgets are dropped by Streamlit whenever the branch mode is not the one
    being rendered.
    """
    image_zoom.inject_styles()

    with st.container(horizontal=True, vertical_alignment="center"):
        columns_per_row = st.select_slider(
            "Columns", options=[2, 3, 4, 5, 6], value=5,
            key=f"fork_columns_{run.run_id}", label_visibility="collapsed",
            help="Grid density",
        )
        if st.button("Include all", key="fork_include_all", type="tertiary"):
            for sample in samples:
                rows.setdefault(sample.sample_id, {})["include"] = True
            _remount_fork_cards(run.run_id)
        if st.button("Exclude all", key="fork_exclude_all", type="tertiary"):
            for sample in samples:
                rows.setdefault(sample.sample_id, {})["include"] = False
            _remount_fork_cards(run.run_id)
        st.caption("Click an image to inspect it full size.")

    thumbnail_size = state.thumbnail_size_for_columns(int(columns_per_row))
    version = st.session_state.get(f"fork_cards_version_{run.run_id}", 0)

    for start in range(0, len(samples), int(columns_per_row)):
        batch = samples[start : start + int(columns_per_row)]
        for column, sample in zip(st.columns(int(columns_per_row)), batch):
            with column:
                _render_fork_card(run, sample, rows, thumbnail_size, version)


def _remount_fork_cards(run_id: str) -> None:
    """Force every card's widgets to be recreated so they pick up `rows` again.

    A keyed checkbox ignores a new `value=` while its key survives, so a bulk toggle
    would change the stored state and leave every box drawn the way it was. Bumping a
    version inside the keys is how the caption editors solve the same problem
    (`state.caption_widget_key`).
    """
    key = f"fork_cards_version_{run_id}"
    st.session_state[key] = st.session_state.get(key, 0) + 1
    st.rerun()


def _render_fork_card(
    run: IngestionRun,
    sample: DatasetSample,
    rows: dict[str, dict],
    thumbnail_size: int,
    version: int,
) -> None:
    """One image: click it to inspect, tick it to include, tier it to weight it."""
    stored = rows.get(sample.sample_id, {})
    include = bool(stored.get("include", not sample.is_excluded))
    tier = str(stored.get("tier", "good"))
    name = Path(sample.image_path).name

    image_zoom.clickable_thumbnail(
        sample.image_path,
        f"fork_{run.run_id}_{sample.sample_id}",
        size=thumbnail_size,
    )

    include = st.checkbox(
        name, value=include, key=f"fork_inc_{sample.sample_id}_v{version}",
        help=name,
    )
    chosen = st.segmented_control(
        "Tier",
        list(Tier.__args__),
        default=tier,
        format_func=lambda name: _FORK_TIER_ICONS[name],
        key=f"fork_tier_{sample.sample_id}_v{version}",
        label_visibility="collapsed",
        help="priority / good / bad — the weight this image trains at",
    )
    # Read-only, and truncated to keep the card one line tall: the caption is what the
    # branch will train against, so it belongs on the card, but editing it here would
    # change the *parent* dataset — that is Curate's job.
    if sample.caption:
        st.caption(
            sample.caption if len(sample.caption) <= 70 else sample.caption[:69] + "…",
            help=sample.caption,
        )

    rows[sample.sample_id] = {"include": include, "tier": str(chosen or tier)}


def _fork_lineage_label(point: training_service.ResumePoint) -> str:
    """Name one training well enough to tell it from its siblings.

    Two parts, because neither alone is enough. `checkpoint_prefix` is what the operator
    typed and what the `.safetensors` files are named after — the only meaningful half —
    but it is not unique: three runs of one dataset here are all called `dh_bd_v1`, at
    two different ranks. The run directory is unique and is literally the folder on disk,
    so the pair always disambiguates. Older runs predate `checkpoint_prefix` and fall
    back to the directory alone rather than showing an empty name.
    """
    directory = point.output_dir.parent.name  # runs/train-<uuid>/checkpoints
    short = f"train-{directory.removeprefix('train-')[:8]}"
    name = str(point.config.get("checkpoint_prefix") or "").strip()
    return f"{name} · {short}" if name else short


def _render_fork_form(
    run: IngestionRun, fork_points: list[training_service.ResumePoint], *, busy: bool
) -> None:
    """Branch a checkpoint into an independent lineage with its own dataset.

    Unlike resume, this leaves the parent checkpoint untouched — every hyperparameter
    that shapes the learning-rate schedule stays pinned to the parent (see the
    caption below), so only the data intervention (images in/out, per-image weight)
    varies between siblings. That is what makes their loss curves comparable at all.
    """
    st.caption(
        "Continues from a checkpoint into a brand-new run — the parent stays intact "
        "and forkable again. Vary the dataset (add/remove images, weight some more "
        "or less) to measure its effect from a shared starting point."
    )

    if not fork_points:
        st.info(
            "Nothing to branch from yet. Launch a run from **New training** first — "
            "every checkpoint it exports becomes a point you can branch at, so a run "
            "with `save_every` 300 leaves you one every 300 micro-steps."
        )
        return

    with _db() as conn:
        fork_counts = {p.training_run_id: training_repo.count_forks_of(conn, p.training_run_id) for p in fork_points}

    # Two steps rather than one flat list. A dataset accumulates runs, and each run now
    # offers every step it exported — 44 points across 5 trainings on the dataset this
    # was built against, where the same step numbers (300, 600, 900…) recur in all of
    # them. Flat, "step 900" appears five times and identifies nothing.
    lineages: dict[Path, list[training_service.ResumePoint]] = {}
    for candidate in fork_points:
        lineages.setdefault(candidate.output_dir, []).append(candidate)

    output_dir = st.selectbox(
        "Training to fork from",
        list(lineages),
        format_func=lambda directory: _fork_lineage_label(lineages[directory][0]),
        key="fork_lineage_select",
    )
    if output_dir is None:
        return

    points = lineages[output_dir]
    already_forked = fork_counts[points[0].training_run_id]
    st.caption(
        f"{points[0].status} · {points[0].started_at:%Y-%m-%d %H:%M} · "
        f"{len(points)} forkable step{'s' if len(points) != 1 else ''}"
        + (f" · already forked {already_forked}×" if already_forked else "")
    )

    point = st.selectbox(
        "Checkpoint to fork",
        points,
        format_func=lambda p: (
            f"step {p.step} of {p.total_steps} · "
            + ("full state" if p.kind == "exact" else "weights only")
        ),
        # Keyed per lineage: a shared key would carry the previous training's selection
        # into a list that no longer contains it.
        key=f"fork_checkpoint_select_{output_dir.parent.name}",
    )
    if point is None:
        return

    if point.kind == "warm":
        # The trainer keeps one restorable state per run and rewrites it on every save,
        # so every step but the last survives only as a weights-only export. Saying this
        # here is the difference between a deliberate warm start and an operator
        # wondering why the branch's first hundred steps look unsettled.
        st.warning(
            f":material/whatshot: **Warm start.** Step {point.step} survives only as a "
            f"weights export, so this branch begins with a cold optimizer — no Adam "
            f"moments, no RNG stream, no sampler position. The weights themselves are "
            f"bit-identical to the parent's. Expect an unsettled first stretch while "
            f"Adam rebuilds its estimates.\n\n"
            f"Siblings forked from this same point are all equally cold, so comparing "
            f"them to **each other** stays valid — but do not read this branch against "
            f"the parent's own curve past step {point.step}. Create a control branch."
        )
    st.caption(
        f":material/info: Fingerprint warning in the branch's log is expected — it's "
        f"the new cache directory, not a corrupt checkpoint. Every branch pays a full "
        f"precache of its own dataset, control included."
    )

    form_state = _fork_form_state(run.run_id)
    lbl_col, trg_col = st.columns([3, 2], vertical_alignment="bottom")
    with lbl_col:
        label = st.text_input(
            "Branch label", value=form_state["label"], key="fork_branch_label",
            help="Used for the exported dataset folder and the checkpoint filename prefix.",
        )
    with trg_col:
        dataset_dir = training_service.dataset_dir_for(run.concept.concept_name)
        trigger_text = (
            training_service.detect_dominant_trigger_word_in_dataset(dataset_dir)
            or run.concept.trigger_word
            or run.concept.concept_name
        )
        st.markdown(
            f"""
            <div style="background: rgba(168, 85, 247, 0.12); border: 1px solid rgba(168, 85, 247, 0.4); border-radius: 8px; padding: 6px 12px; margin-bottom: 2px;">
                <div style="font-size: {_FS_LABEL}; color: #cbd5e1; text-transform: uppercase; font-weight: 600; letter-spacing: 0.5px; display: flex; align-items: center; gap: 4px;">
                    🏷️ <span>Trigger Word / Palabra Clave</span>
                </div>
                <div style="font-size: {_FS_TRIGGER}; font-weight: 700; color: #c084fc; font-family: monospace; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                    {trigger_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    form_state["label"] = label

    with st.container(horizontal=True):
        # Clamped rather than restored verbatim: a stored total from a checkpoint at step
        # 300 is below the minimum of one picked at step 2700, and number_input rejects a
        # value under its own min_value.
        stored_total = form_state["total_steps"]
        total_steps = st.number_input(
            "Total steps", min_value=point.step + 1,
            value=max(int(stored_total or point.total_steps), point.step + 1), step=100,
            key="fork_total_steps",
        )
        save_every = st.number_input(
            "Save every", min_value=1, step=25,
            value=int(form_state["save_every"] or point.config.get("save_every") or 300),
            key="fork_save_every",
        )
    form_state["total_steps"] = int(total_steps)
    form_state["save_every"] = int(save_every)

    pinned = " · ".join(f"{name}={point.config.get(name)}" for name in _FORK_PINNED_LABELS)
    st.caption(
        f"Pinned to the parent — varying these would confound the data intervention: {pinned}"
    )

    samples = run.concept.samples
    images_tab, weights_tab = st.tabs(["Images", "Weights"])

    with images_tab:
        _render_fork_images(run, samples, form_state["rows"])
    included_ids = {
        sample_id for sample_id, row in form_state["rows"].items() if row["include"]
    }

    with weights_tab:
        weights = form_state["weights"]
        with st.container(horizontal=True):
            w_priority = st.number_input(
                "Priority weight", min_value=0.01, value=float(weights["priority"]),
                step=0.1, key="fork_w_priority",
            )
            w_good = st.number_input(
                "Good weight", min_value=0.01, value=float(weights["good"]),
                step=0.1, key="fork_w_good",
            )
            w_bad = st.number_input(
                "Bad weight", min_value=0.01, value=float(weights["bad"]),
                step=0.1, key="fork_w_bad",
            )
        weights.update(priority=float(w_priority), good=float(w_good), bad=float(w_bad))
        counts = tier_counts(
            {sample_id: form_state["rows"][sample_id]["tier"] for sample_id in included_ids},
            len(included_ids),
        )
        st.caption(
            f"{counts['priority']} priority (×{w_priority}) · "
            f"{counts['good']} good (×{w_good}) · {counts['bad']} bad (×{w_bad})"
        )
        st.caption(
            ":material/warning: Weights are a per-image learning rate, not a filter — "
            "the batch is not renormalized, so down-weighting reduces an image's "
            "contribution without excluding it. The logged loss excludes the weight "
            "by design, so this chart will not visibly react to a weight-only change "
            "even though training does."
        )

    def _launch(*, as_control: bool) -> None:
        if not as_control and not label.strip():
            st.error("Branch label is required.")
            return
        branch_label = "control" if as_control else label.strip()
        dataset_name = f"{run.concept.concept_name}__{naming.slugify(branch_label)}"
        if dataset_name == run.concept.concept_name:
            st.error("Branch label must differ from the parent dataset.")
            return

        if as_control:
            selected_ids = {s.sample_id for s in samples if not s.is_excluded}
            tiers: dict[str, Tier] = {}
            profile = None
        else:
            selected_ids = set(included_ids)
            tiers = {
                sample_id: form_state["rows"][sample_id]["tier"]
                for sample_id in included_ids
            }
            profile = WeightProfile(priority=w_priority, good=w_good, bad=w_bad)

        if not selected_ids:
            st.error("At least one image must be included.")
            return

        selected_samples = [
            s.model_copy(update={"is_excluded": False})
            for s in samples if s.sample_id in selected_ids
        ]
        content_hash = dataset_service.compute_content_hash(selected_samples)

        with st.spinner("Exporting branch dataset and pre-caching…"):
            export_result = export_service.export_branch_dataset(
                selected_samples, dataset_name, tiers=tiers or None, profile=profile
            )
            if tiers and not export_result.weights_are_effective:
                st.error(
                    "The chosen weights resolve to no effective change (all ×1.0) — "
                    "this branch would train identically to a control. Adjust the "
                    "weight profile or the tier assignment."
                )
                return

            with _db() as conn:
                try:
                    training_service.fork_training(
                        conn,
                        dataset_run_id=run.run_id,
                        fork_point=point,
                        branch=training_service.BranchSpec(
                            label=branch_label,
                            dataset_name=dataset_name,
                            trigger_word=run.concept.trigger_word,
                            dataset_content_hash=content_hash,
                            weight_profile=profile.model_dump() if profile else {},
                        ),
                        total_steps=int(total_steps),
                        save_every=int(save_every),
                    )
                except (
                    training_service.PrecacheFailed,
                    training_service.ForkUnavailable,
                ) as exc:
                    st.error(str(exc))
                    return
        _go_to_monitor(run.run_id)

    with st.container(horizontal=True):
        if st.button(
            "Create branch", icon=":material/call_split:", key="fork_create_branch",
            disabled=busy,
            help=_BUSY_HELP if busy else (
                "Use this when you're changing something — images included/excluded, "
                "or per-image weights (Images/Weights tabs above). "
                "¿Vas a cambiar algo (imágenes o pesos)? → Create branch"
            ),
        ):
            _launch(as_control=False)
        if st.button(
            "Create control branch", icon=":material/verified:", key="fork_create_control",
            disabled=busy,
            help=_BUSY_HELP if busy else (
                "Use this for the untouched baseline — same dataset, neutral weights, "
                "same starting checkpoint as its sibling — so you have something fair "
                "to compare a changed branch against. "
                "¿Necesitas una rama \"testigo\" sin cambios para comparar contra la "
                "anterior? → Create control branch"
            ),
        ):
            _launch(as_control=True)


def _monitor_run_label(run: training_repo.TrainingRun) -> str:
    """Name a run in the Monitor's picker, branches included."""
    directory = Path(str(run.config.get("output_dir") or "")).parent.name
    short = f"train-{directory.removeprefix('train-')[:8]}" if directory else "—"
    name = str(run.config.get("checkpoint_prefix") or "").strip()
    head = f"{name} · {short}" if name else short
    if run.branch_label:
        head = f"{head} · branch “{run.branch_label}”"
    when = f"{run.started_at:%Y-%m-%d %H:%M}" if run.started_at else "—"
    stars = run_verdict.parse(run.verdict)
    rated = f" · {run_verdict.stars(stars)}" if stars else ""
    return f"{head} · {run.status} · {when}{rated}"


def _render_monitor(
    run: IngestionRun, train_runs: list[training_repo.TrainingRun]
) -> None:
    """Progress and log for one of this dataset's runs — live or finished.

    Being able to pick the run is what keeps a log readable after the process exits:
    this page used to show progress only while `status == "running"`, so the chart and
    log of a run vanished at the moment it became worth reading. It is also the only way
    to reach a branch's log without leaving the page.
    """
    st.caption(
        "Live progress and log output. Runs stay here after they finish, so a branch "
        "and its control can be read back side by side — the Metrics page overlays "
        "their curves."
    )

    if not train_runs:
        st.info("This dataset has no training runs yet.")
        return

    # One entry per launch, deliberately — unlike the fork picker, which collapses a
    # resumed lineage to one point. Two launches sharing an output_dir offer the same
    # checkpoint but wrote *different* log files, and reading either is the whole point
    # of this mode.
    running = next((r for r in train_runs if r.status == "running"), None)
    selected = st.selectbox(
        "Run",
        train_runs,
        index=train_runs.index(running) if running is not None else 0,
        format_func=_monitor_run_label,
        key=f"monitor_run_select_{run.run_id}",
    )
    if selected is None:
        return

    # Only a live run needs the 5s refresh; polling a finished run would re-read a log
    # and a CSV that cannot change again.
    _announce_finished()
    if selected.status == "running":
        _render_live_run(selected.training_run_id)
    else:
        _render_run_body(selected)


_FINISHED_NOTICE_KEY = "train_finished_notice"


def _announce_finished() -> None:
    """Toast and tab title for a run that ended while this page was open — once."""
    notice = st.session_state.pop(_FINISHED_NOTICE_KEY, None)
    if not notice:
        return
    _, status = notice
    done = status == "completed"
    message = (
        "Entrenamiento terminado. Prueba los checkpoints y registra tu veredicto."
        if done
        else f"El entrenamiento terminó con estado «{status}». Revisa el log."
    )
    st.toast(message, icon=":material/check_circle:" if done else ":material/error:")
    # The tab title is what a background tab can still show; the toast is for this one.
    title = "✅ Entrenamiento terminado" if done else "⚠️ Entrenamiento falló"
    components.html(
        f"<script>window.parent.document.title = {json.dumps(title)};</script>", height=0
    )


@st.fragment(run_every="5s")
def _render_live_run(training_run_id: str) -> None:
    with _db() as conn:
        run = training_repo.get_training_run(conn, training_run_id)
        if run is None:
            return

        alive = training_runner.is_process_alive(run.pid)
        if not alive and run.status == "running":
            training_service.finalize_dead_run(conn, run, fallback_status="failed")
            run = training_repo.get_training_run(conn, training_run_id)
            if run is None:
                return
            # The fragment has just seen the run end: tell the operator, and rerun the whole
            # page so the monitor swaps to the finished-run view (with the verdict form open)
            # instead of waiting for the next manual interaction.
            st.session_state[_FINISHED_NOTICE_KEY] = (run.training_run_id, run.status)
            st.rerun()

    _render_run_body(run)


_LEVEL_ICON = {
    "ok": ":green[:material/check_circle:]",
    "watch": ":orange[:material/warning:]",
    "problem": ":red[:material/error:]",
    "unknown": ":gray[:material/hourglass_empty:]",
}
_LEVEL_HEADLINE = {
    "ok": ("Todo normal", "green"),
    "watch": ("Conviene revisar", "orange"),
    "problem": ("Hay un problema", "red"),
    "unknown": ("Calentando…", "gray"),
}


@st.cache_data(show_spinner=False)
def _load_peer_curve(csv_path: str) -> tuple[list[int], list[float]]:
    """A finished run's (step, loss) series. Cached: a completed run's log cannot change."""
    try:
        frame = pd.read_csv(csv_path, usecols=["step", "loss"])
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return [], []
    return frame["step"].astype(int).tolist(), frame["loss"].astype(float).tolist()


def _peer_runs(run: training_repo.TrainingRun) -> list[training_repo.TrainingRun]:
    """Earlier completed runs on the same dataset and architecture, long enough to compare.

    Architecture matters: a Krea 2 run's loss (~0.05) and step time say nothing about an
    LTX 2.3 run's (~0.58), so mixing them made every LTX run look "above range".
    """
    arch = training_service.model_arch_of(run.config)
    with _db() as conn:
        candidates = training_repo.list_training_runs(conn, run.dataset_run_id)
    return [
        other
        for other in candidates
        if other.kind == "train"
        and other.status == "completed"
        and other.training_run_id != run.training_run_id
        and training_service.model_arch_of(other.config) == arch
        and run_health.is_usable_peer(other.metrics)
    ]


def _peer_stats(
    run: training_repo.TrainingRun, peers: list[training_repo.TrainingRun]
) -> list[dict[str, float]]:
    stats: list[dict[str, float]] = []
    for peer in peers:
        m = peer.metrics
        entry: dict[str, float] = {}
        steps = float(m.get("steps_executed") or 0)
        if steps > 0 and m.get("loss_spike_count") is not None:
            entry["spike_rate"] = float(m["loss_spike_count"]) / steps
        # The gradient's scale follows lr and rank, so it is only comparable between runs
        # that share both; loss spikes and speed do not depend on them that way.
        same_optimizer = all(
            peer.config.get(key) == run.config.get(key) for key in ("lr", "lora_rank")
        )
        if m.get("grad_norm_p50") and same_optimizer:
            entry["grad_norm_p50"] = float(m["grad_norm_p50"])
        if m.get("median_seconds_per_logged_step"):
            entry["seconds_per_step"] = float(m["median_seconds_per_logged_step"])
        stats.append(entry)
    return stats


def _render_health_summary(
    run: training_repo.TrainingRun,
    df: pd.DataFrame,
    peers: list[training_repo.TrainingRun],
    learning: run_health.Learning | None,
    band: run_health.PeerBand | None,
) -> None:
    """Plain-language state of the run: where it is, how long is left, whether to worry."""
    current_step = int(df["step"].iloc[-1])
    total_steps = int(run.config.get("total_steps") or current_step)
    save_every = int(run.config.get("save_every") or 250)
    progress = min(1.0, max(0.0, current_step / max(1, total_steps)))
    finished = run.status != "running"
    epoch = int(df["epoch"].iloc[-1]) if "epoch" in df.columns else None

    losses = df["loss"].astype(float).tolist()
    grad_norms = df["grad_norm"].astype(float).tolist() if "grad_norm" in df.columns else []
    secs = df["secs"].astype(float).tolist() if "secs" in df.columns else []
    checks = run_health.health_checks(
        losses=losses, grad_norms=grad_norms, seconds_per_step=secs, peers=_peer_stats(run, peers)
    )
    level = run_health.worst_level(checks)
    headline, color = _LEVEL_HEADLINE[level]
    if finished and level == "ok":
        headline = "Terminó sin incidencias"

    remaining = None if finished else run_health.seconds_remaining(
        current_step, total_steps, float(pd.Series(secs[-50:]).median()) if secs else None
    )
    left = f" · quedan ~{run_health.format_duration(remaining)}" if remaining is not None else ""
    with st.container(border=True):
        top, side = st.columns([4, 1.4], vertical_alignment="center")
        top.markdown(f"#### :{color}[{headline}]")
        side.markdown(
            f"<div style='text-align:right;opacity:.85'>Paso <b>{current_step:,}</b> / {total_steps:,}</div>",
            unsafe_allow_html=True,
        )
        st.progress(progress, text=f"{progress:.0%}{left}" + (f" · época {epoch}" if epoch else ""))

        st.markdown(_learning_sentence(learning, band, current_step))

        for check in checks:
            st.markdown(f"{_LEVEL_ICON[check.level]} **{check.label}** — {check.detail}")

        if peers:
            st.caption(
                f"Comparado con {len(peers)} corrida(s) completada(s) previa(s) sobre este mismo dataset."
            )
        else:
            st.caption("Sin corridas previas completadas sobre este dataset: no hay con qué comparar todavía.")

        first = max(save_every, int((total_steps * 0.60) // save_every * save_every))
        last = int((total_steps * 0.85) // save_every * save_every)
        if last >= first and not finished:
            st.caption(
                f":material/lightbulb: Checkpoints a comparar primero: pasos {first:,} a {last:,} "
                "(regla general del 60–85 % del total, no una medición)."
            )

    with st.expander("Detalle numérico"):
        _render_numeric_detail(df, losses, grad_norms)


def _learning_sentence(
    learning: run_health.Learning | None, band: run_health.PeerBand | None, current_step: int
) -> str:
    if learning is None:
        return "Esperando los primeros pasos…"
    loss = f"{learning.smoothed_loss:.3f}"
    if learning.state == "warming_up":
        text = f"**Aprendizaje:** recién empezando; el loss ronda {loss} pero aún varía mucho entre pasos."
    elif learning.state == "falling":
        text = f"**Aprendizaje:** el loss sigue bajando (ahora ~{loss})."
    elif learning.state == "rising":
        text = f"**Aprendizaje:** el loss lleva un rato subiendo (ahora ~{loss}); vigílalo."
    elif learning.levelled_since is None or learning.levelled_since <= current_step * 0.1:
        text = (
            f"**Aprendizaje:** el loss apenas se ha movido desde el inicio (~{loss}): su variación es menor "
            "que su propio ruido. Es lo habitual en un LoRA de personaje; el loss no mide el parecido."
        )
    else:
        text = (
            f"**Aprendizaje:** el loss se estabilizó desde el paso ~{learning.levelled_since:,} (~{loss}). "
            "Que ya no baje no significa que el parecido no siga mejorando."
        )
    if band is not None and band.steps:
        index = min(range(len(band.steps)), key=lambda i: abs(band.steps[i] - current_step))
        low, mid, high = band.low[index], band.mid[index], band.high[index]
        where = "dentro del rango" if low * 0.97 <= learning.smoothed_loss <= high * 1.03 else (
            "por encima del rango" if learning.smoothed_loss > high else "por debajo del rango"
        )
        rango = f"{low:.3f}" if abs(high - low) < 0.0005 else f"{low:.3f}–{high:.3f}"
        text += f" En este paso, tus corridas previas estaban en {rango}: esta va {where}."
    return text


def _render_numeric_detail(df: pd.DataFrame, losses: list[float], grad_norms: list[float]) -> None:
    window = run_health.smoothing_window(len(losses))
    head = sum(losses[:window]) / max(1, len(losses[:window]))
    tail = sum(losses[-window:]) / max(1, len(losses[-window:]))
    cols = st.columns(4)
    cols[0].metric("Loss al inicio", f"{head:.4f}", help=f"Media de los primeros {window} updates.")
    cols[1].metric("Loss reciente", f"{tail:.4f}", delta=f"{tail - head:+.4f}", delta_color="off",
                   help=f"Media de los últimos {window} updates, y cuánto cambió desde el inicio.")
    cols[2].metric("Picos", run_health.count_spikes(losses),
                   help=f"Updates con loss mayor a {run_health.SPIKE_FACTOR:g}× la mediana del run.")
    if grad_norms:
        cols[3].metric("Gradiente (mediana)", f"{float(pd.Series(grad_norms[-25:]).median()):.4f}")
    if "lr" in df.columns:
        st.caption(f"Learning rate actual: {float(df['lr'].iloc[-1]):.2e}")


def _render_loss_chart(
    df: pd.DataFrame,
    band: run_health.PeerBand | None,
    save_every: int,
) -> None:
    """Smoothed loss over a faint raw trace, with the peers' range behind it."""
    import altair as alt

    steps = df["step"].astype(int).tolist()
    losses = df["loss"].astype(float).tolist()
    smooth = run_health.rolling_mean(losses, run_health.smoothing_window(len(losses)))
    frame = pd.DataFrame({"step": steps, "raw": losses, "smooth": smooth})
    x = alt.X("step:Q", title="Paso")
    # Zoom the axis to the smoothed range: a few spikes to 0.6 would otherwise flatten the
    # curve that is the whole point. Raw spikes just run off the top.
    top = max(smooth) * 1.5
    if band is not None:
        top = max(top, max(band.high) * 1.2)
    scale = alt.Scale(domain=[0, top], clamp=True)
    layers = []
    if band is not None:
        band_frame = pd.DataFrame(
            {"step": band.steps, "low": band.low, "high": band.high, "mid": band.mid}
        )
        layers.append(
            alt.Chart(band_frame).mark_area(opacity=0.18, color="#94a3b8").encode(
                x=x, y=alt.Y("low:Q", title="Loss", scale=scale), y2="high:Q"
            )
        )
        layers.append(
            alt.Chart(band_frame).mark_line(color="#94a3b8", strokeDash=[4, 4]).encode(x=x, y=alt.Y("mid:Q", scale=scale))
        )
    layers.append(alt.Chart(frame).mark_line(color="#38bdf8", opacity=0.18).encode(x=x, y=alt.Y("raw:Q", scale=scale)))
    layers.append(alt.Chart(frame).mark_line(color="#38bdf8", strokeWidth=2.5).encode(x=x, y=alt.Y("smooth:Q", scale=scale)))
    if save_every > 0:
        marks = pd.DataFrame({"step": list(range(save_every, steps[-1] + 1, save_every))})
        if not marks.empty:
            layers.append(alt.Chart(marks).mark_rule(color="#f59e0b", opacity=0.35, strokeDash=[2, 3]).encode(x=x))
    chart = alt.layer(*layers).properties(height=260)
    st.altair_chart(chart, use_container_width=True)
    note = "Línea gruesa: media de 50 updates · línea tenue: cada update · naranja: checkpoints"
    if band is not None:
        note += f" · banda gris: rango de {band.count} corrida(s) previa(s)"
    st.caption(note)


def _read_train_log(run: training_repo.TrainingRun) -> pd.DataFrame | None:
    csv_path = training_service.training_log_csv_path(run)
    if not csv_path.is_file():
        return None
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return None
    if df.empty or "step" not in df.columns or "loss" not in df.columns:
        return None
    return df


def _last_update_line(df: pd.DataFrame, total_steps: int) -> str:
    """The log's newest row as one line, in place of eight lines of console output."""
    row = df.iloc[-1]
    parts = [f"Paso {int(row['step']):,}" + (f"/{total_steps:,}" if total_steps else "")]
    parts.append(f"loss {float(row['loss']):.4f}")
    if "grad_norm" in df.columns:
        parts.append(f"gnorm {float(row['grad_norm']):.3f}")
    if "lr" in df.columns:
        parts.append(f"lr {float(row['lr']):.2e}")
    if "secs" in df.columns and float(row["secs"]) > 0:
        parts.append(f"{float(row['secs']):.2f} s/it")
    return "Último update · " + " · ".join(parts)


def _render_verdict_form(run: training_repo.TrainingRun) -> None:
    """Record how the finished run actually turned out — the one thing loss cannot say."""
    saved = run_verdict.parse(run.verdict)
    key = f"verdict_{run.training_run_id}"
    title = f"Tu veredicto · {run_verdict.stars(saved)}" if saved else "Tu veredicto sobre esta corrida"
    with st.expander(title, expanded=saved is None):
        st.caption(
            "Prueba los pesos y anota qué tal quedaron. Con varias corridas anotadas, el historial "
            "podrá decir qué paso suele ganar y qué ajustes funcionan para tu dataset."
        )
        _, files = _list_run_loras(run)
        steps = sorted({info.step for info in files if info.step > 0})
        options: list[int | None] = [None, *steps]
        default_step = saved.best_step if saved and saved.best_step in options else None

        stars_value = st.feedback("stars", key=f"{key}_stars")
        rating = (stars_value + 1) if stars_value is not None else (saved.rating if saved else None)
        if saved and stars_value is None:
            st.caption(f"Valoración guardada: {run_verdict.stars(saved)}")
        best = st.selectbox(
            "Mejor checkpoint",
            options,
            index=options.index(default_step),
            format_func=lambda step: "Ninguno sirvió / no lo sé" if step is None else f"paso {step:,}",
            key=f"{key}_best",
        )
        tags = st.pills(
            "Cómo quedó",
            list(run_verdict.TAGS),
            selection_mode="multi",
            default=list(saved.tags) if saved else [],
            format_func=lambda tag: run_verdict.TAGS[tag],
            key=f"{key}_tags",
        )
        note = st.text_area("Nota", value=saved.note if saved else "", key=f"{key}_note", height=80)

        save_col, clear_col, _ = st.columns([1, 1, 4])
        if save_col.button("Guardar", type="primary", disabled=rating is None, key=f"{key}_save"):
            with _db() as conn:
                training_service.save_verdict(
                    conn, run.training_run_id,
                    rating=int(rating or 0), best_step=best, tags=list(tags or []), note=note,
                )
            st.rerun()
        if saved and clear_col.button("Borrar", key=f"{key}_clear"):
            with _db() as conn:
                training_service.clear_verdict(conn, run.training_run_id)
            st.rerun()


def _render_run_body(run: training_repo.TrainingRun) -> None:
    status_line = f"Training · {run.status} · started {run.started_at}"
    if run.duration_seconds:
        status_line += f" · {run.duration_seconds / 60:.1f} min"
    if run.cost_estimate is not None:
        status_line += f" · ~${run.cost_estimate:.2f}"
    st.caption(status_line)
    if run.status == "failed" and run.error_message:
        st.caption(f"⚠ {run.error_message}")

    df = _read_train_log(run)
    if df is not None:
        peers = _peer_runs(run)
        steps = df["step"].astype(int).tolist()
        losses = df["loss"].astype(float).tolist()
        learning = run_health.assess_learning(steps, losses)
        band = run_health.peer_band(
            steps,
            [
                curve
                for peer in peers
                if (curve := _load_peer_curve(str(training_service.training_log_csv_path(peer))))[0]
            ],
        )
        _render_health_summary(run, df, peers, learning, band)
        _render_loss_chart(df, band, int(run.config.get("save_every") or 0))
        st.caption(_last_update_line(df, int(run.config.get("total_steps") or 0)))

    log_text = _tail_log(run.log_path)
    with st.expander("Log completo", expanded=df is None):
        st.code(log_text or "Waiting for output…", language=None, height=240)

    if run.status != "running" and run.kind == "train":
        _render_verdict_form(run)

    _render_generated_loras(run)

    if run.status == "running":
        if st.button("Stop training", icon=":material/stop:"):
            with _db() as conn:
                training_service.stop_training(conn, run.training_run_id)
            st.rerun()


def _list_run_loras(
    run: training_repo.TrainingRun,
) -> tuple[Path | None, list[checkpoint_files.CheckpointFileInfo]]:
    raw_output_dir = run.config.get("output_dir")
    if not raw_output_dir:
        return None, []
    output_dir = Path(str(raw_output_dir))
    if not output_dir.is_dir():
        return output_dir, []
    files = checkpoint_files.list_checkpoint_files(output_dir)
    # Put FINAL first, then newest steps first.
    files.sort(key=lambda info: (info.is_final, info.step), reverse=True)
    return output_dir, files


def _format_lora_option(info: checkpoint_files.CheckpointFileInfo) -> str:
    try:
        size_mb = info.path.stat().st_size / (1024 * 1024)
        size_str = f"{size_mb:.1f} MB"
    except OSError:
        size_str = "—"
    tag = "FINAL" if info.is_final else f"step {info.step}"
    resolution = f" · {info.resolution}px" if info.resolution else ""
    return f"{info.path.name} ({tag} · {size_str}{resolution})"


def _render_lora_download_control(path: Path, key_prefix: str, label: str) -> None:
    """Two-step download so Streamlit only reads the .safetensors bytes on demand."""
    ready_key = f"{key_prefix}_ready"
    if st.session_state.get(ready_key) == str(path) and path.is_file():
        st.download_button(
            label,
            data=path.read_bytes(),
            file_name=path.name,
            mime="application/octet-stream",
            type="primary",
            icon=":material/download:",
            key=f"{key_prefix}_dl_{path.name}",
        )
    elif st.button(
        "Preparar descarga",
        icon=":material/download:",
        help=path.name,
        key=f"{key_prefix}_prep_{path.name}",
    ):
        st.session_state[ready_key] = str(path)
        st.rerun()


def _render_generated_loras(run: training_repo.TrainingRun) -> None:
    output_dir, files = _list_run_loras(run)
    if not files:
        if run.status == "completed" and output_dir is not None:
            st.caption(
                f"No se encontraron archivos `.safetensors` en `{display_path(output_dir)}`."
            )
        return

    with st.container(border=True):
        st.markdown("#### LoRAs generados")
        if output_dir is not None:
            st.caption(f"Ruta en disco: `{display_path(output_dir)}`")

        selected = st.selectbox(
            "Archivo LoRA",
            files,
            index=0,
            format_func=_format_lora_option,
            key=f"lora_select_{run.training_run_id}",
        )
        if selected is not None:
            _render_lora_download_control(
                selected.path,
                key_prefix=f"monitor_lora_{run.training_run_id}",
                label=f"Descargar {selected.path.name}",
            )


def _tail_log(log_path: str) -> str:
    path = Path(log_path)
    if not path.is_file():
        return ""
    size = path.stat().st_size
    offset = max(0, size - LOG_TAIL_BYTES)
    text, _ = training_runner.read_log_tail(log_path, since_offset=offset)
    # The training loop's step progress prints "\r" + text with end="" — a
    # terminal-style overwrite-in-place bar. Redirected to a log file (as this
    # detached run's stdout is) there's no terminal to interpret that, so every
    # step's update just accumulates with no "\n" between them. splitlines()
    # treats bare "\r" as a line boundary same as "\n", so this recovers one
    # line per step instead of one line for the whole run.
    return "\n".join(text.splitlines())

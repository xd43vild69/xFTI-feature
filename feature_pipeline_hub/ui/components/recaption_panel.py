"""Batch AI recaptioning from the curation grid.

Captions come from the same Qwen3-VL-4B that Krea 2 uses as its text encoder,
run as a subprocess against the training runtime's own venv and model copy
(see recaption_runner.py). A batch costs a few seconds of model load plus
roughly two seconds per image on GPU, so the run is shown with live progress
rather than a spinner.
"""

import time

import streamlit as st

import state
import step_telemetry
from feature_pipeline.application import recaption_service
from feature_pipeline.application.recaption_service import RecaptionMethod
from feature_pipeline.domain.models import DatasetSample, IngestionRun
from feature_pipeline.infrastructure import recaption_runner

MODE_KEY = "recaption_mode"
HOW_KEY = "recaption_how"

MODE_LABELS = {
    "subject": "Subject (Character)",
    "scenery": "Scenery",
    "location": "Location (LoRA)",
}

# What each mode leaves *out* is the point — that is what the trigger word ends up
# carrying (except `scenery`, which describes the environment in detail). See domain/caption_schema.py.
MODE_HELP = {
    "subject": "Shot, pose, clothing, background and light. Says nothing about the "
    "face, hair or build, so the trigger word learns those.",
    "scenery": "Detailed place elements, architecture, materials, objects and light. "
    "Downplays or omits any person in the scene.",
    "location": "Time of day, weather, light and whatever is passing through. Says "
    "nothing about the architecture or style, so the trigger word learns those.",
}


# What a recaption does with the caption an image already has. The first is the old
# default; the other two show the model the current text (trigger word removed).
HOW_LABELS: dict[RecaptionMethod, str] = {
    "scratch": "Desde cero",
    "add": "Añadir a lo escrito",
    "revise": "Revisar lo escrito",
}
HOW_HELP: dict[RecaptionMethod, str] = {
    "scratch": "Ignora el caption actual: la IA escribe uno nuevo y lo reemplaza.",
    "add": "Conserva el caption y le agrega al final solo lo que aún no dice. Una imagen "
    "sin caption se escribe desde cero.",
    "revise": "Corrige solo lo que la imagen contradice y deja el resto con las mismas "
    "palabras. Más lento: va imagen por imagen.",
}


def render_action(run: IngestionRun, targets: list[DatasetSample]) -> None:
    """The recaption button for the images the action bar's scope reaches.

    Always drawn, so the action is findable before anything is selected; it is disabled,
    with the reason as its tooltip, when there is nothing in scope or the GPU is busy.
    """
    try:
        recaption_runner.resolve_environment()
    except recaption_runner.RecaptionUnavailable as exc:
        st.button("Recaption", icon=":material/auto_awesome:", disabled=True,
                  help=str(exc), key=f"selbar_recaption_{run.run_id}")
        return

    training_active = state.is_training_active()
    if training_active:
        reason = "La GPU está entrenando: el recaption espera a que termine."
    elif not targets:
        reason = "No hay imágenes en este alcance."
    else:
        reason = "Elige un modo y regenera los captions de estas imágenes con Qwen3-VL."

    if st.button(
        f"Recaption {len(targets)}" if targets else "Recaption",
        icon=":material/auto_awesome:",
        type="primary",
        disabled=training_active or not targets,
        help=reason,
        key=f"selbar_recaption_{run.run_id}",
    ):
        st.session_state.pop(MODE_KEY, None)
        _render_recaption_dialog(run, targets)


def open_dialog(run: IngestionRun, targets: list[DatasetSample]) -> None:
    """Open the recaption dialog on `targets` from somewhere other than its own button."""
    st.session_state.pop(MODE_KEY, None)
    _render_recaption_dialog(run, targets)


@st.dialog("Recaption")
def _render_recaption_dialog(run: IngestionRun, samples: list[DatasetSample]) -> None:
    """Ask the user which caption focus mode to use, then run the batch."""
    st.caption(f"{len(samples)} image(s) selected · ~2s per image on GPU.")
    chosen = st.radio(
        "Select focus mode",
        list(MODE_HELP),
        index=None,
        key=MODE_KEY,
        format_func=lambda mode: MODE_LABELS[mode],
        captions=list(MODE_HELP.values()),
    )

    how = st.radio(
        "Qué hacer con el caption actual",
        list(HOW_LABELS),
        key=HOW_KEY,
        format_func=lambda key: HOW_LABELS[key],
        captions=list(HOW_HELP.values()),
    )
    st.caption("«Añadir» y «Revisar» envían una instrucción por imagen, así que tardan más que «Desde cero».")

    if st.button(
        f"Start recaption ({len(samples)})",
        type="primary",
        icon=":material/auto_awesome:",
        disabled=chosen is None,
        use_container_width=True,
        key=f"btn_recaption_start_{run.run_id}",
    ):
        run_batch(
            run,
            samples,
            mode=st.session_state.get(MODE_KEY) or "subject",
            method=how,
        )


def run_batch(
    run: IngestionRun,
    samples: list[DatasetSample],
    *,
    mode: str,
    method: RecaptionMethod = "scratch",
) -> None:
    """Recaption `samples` with live progress. Also used by the Metrics page's Images tab."""
    started = time.time()
    total = len(samples)

    progress = st.progress(0.0, text="Loading Qwen3-VL…")
    done = failed = unchanged = 0

    with st.status(f"Recaptioning {total} image(s)", expanded=True) as status:
        for event in recaption_service.recaption_samples(
            samples, run.concept.trigger_word, mode=mode, method=method
        ):
            if event.kind == "loaded":
                status.write(f"Model loaded on {event.device} in {event.seconds}s.")
                if event.device == "cpu":
                    # The worker falls back to CPU when the GPU is too full to load
                    # the model. It finishes rather than failing the batch, but at
                    # minutes per image instead of ~2s — worth saying out loud, since
                    # otherwise the only symptom is that nothing seems to happen.
                    st.warning(
                        "Running on CPU because the GPU was busy — expect minutes per "
                        "image instead of ~2s. Free the VRAM (close ComfyUI or another "
                        "model) and re-run for the fast path.",
                        icon=":material/warning:",
                    )

            elif event.kind == "caption":
                sample = _find(samples, event.sample_id)
                if sample is not None:
                    state.apply_recaption(
                        sample, event.caption, source=recaption_service.HISTORY_SOURCE[method]
                    )
                done += 1
                progress.progress(done / total, text=f"{done}/{total} captioned")

            elif event.kind == "unchanged":
                unchanged += 1
                progress.progress((done + unchanged) / total, text=f"{done}/{total} captioned")

            elif event.kind == "error":
                failed += 1
                status.write(f":material/warning: {event.message}")

            elif event.kind == "failed":
                status.update(label="Recaption failed", state="error")
                st.error(event.message)
                step_telemetry.record_step(run.run_id, "recaption", time.time() - started, error_count=failed + 1)
                return

        label = f"Recaptioned {done}/{total}"
        if unchanged:
            label += f" · {unchanged} sin nada nuevo"
        if failed:
            label += f" · {failed} failed"
        status.update(label=label, state="complete", expanded=bool(failed))
        step_telemetry.record_step(run.run_id, "recaption", time.time() - started, error_count=failed)

    # st.rerun() below refreshes the caption widgets (their keys are versioned by
    # apply_recaption), but it also wipes whatever the status/progress widgets
    # above just rendered — a plain rerun happens fast enough that the summary
    # never gets read. st.toast is the one widget documented to survive exactly
    # one rerun, so it's what carries the result across.
    st.toast(label, icon=":material/auto_awesome:" if not failed else ":material/warning:")
    st.rerun()


def _find(samples: list[DatasetSample], sample_id: str) -> DatasetSample | None:
    return next((s for s in samples if s.sample_id == sample_id), None)

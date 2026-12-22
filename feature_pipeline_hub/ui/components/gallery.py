"""Step 2: curation grid — square thumbnails with editable captions.

Renders whichever dataset is active in the context bar.
"""

import hashlib
import html
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import state
from components import image_zoom, recaption_panel
from feature_pipeline.application import curation_flow as flow
from feature_pipeline.application import quality_service as quality
from feature_pipeline.domain.models import DatasetSample, IngestionRun

# Each filter takes the sample and the concept's trigger word.
# Each test takes (sample, trigger word, the run's normalization limit).
FILTERS = {
    "Active": lambda s, trigger, side: not s.is_excluded,
    "All": lambda s, trigger, side: True,
    "Duplicates": lambda s, trigger, side: s.is_duplicate and not s.is_excluded,
    "Invalid": lambda s, trigger, side: not s.is_valid and not s.is_excluded,
    "No caption": lambda s, trigger, side: not s.is_excluded
    and quality.describes_nothing(s.caption, trigger),
    # The companion to the normalize dialog: pick this, select what it shows, resize.
    "Oversized": lambda s, trigger, side: not s.is_excluded
    and max(s.metrics.width, s.metrics.height) > side,
    "Excluded": lambda s, trigger, side: s.is_excluded,
}


@st.dialog("Editar captions")
def _render_caption_dialog(run: IngestionRun, targets: list[DatasetSample]) -> None:
    """Batch caption edits: replace a word, or append one to the end.

    The images it touches are the ones in the action bar's scope, stated here rather
    than chosen here: a second selector inside the dialog is what let "all" and "the
    ones I ticked" be confused.
    """
    if not targets:
        st.warning("No hay imágenes en este alcance. Cambia el alcance o selecciona algunas.")
        return

    st.caption(f"{len(targets)} imagen(es) en el alcance.")

    mode = st.radio(
        "Acción",
        ["Reemplazar", "Añadir"],
        horizontal=True,
        key=f"caption_mode_{run.run_id}",
        captions=[
            "Cambia una palabra exacta por otra.",
            "Añade una palabra al final, si no está ya.",
        ],
    )

    if mode == "Reemplazar":
        _render_replace_form(run, targets)
    else:
        _render_append_form(run, targets)


def _render_replace_form(run: IngestionRun, targets: list[DatasetSample]) -> None:
    old_word = st.text_input(
        "Palabra exacta a buscar (case-sensitive)",
        placeholder="ej. cat",
        key=f"rename_old_{run.run_id}",
    )
    new_word = st.text_input(
        "Reemplazar por",
        placeholder="ej. dog",
        key=f"rename_new_{run.run_id}",
    )

    matching_samples, total_matches = state.preview_replace_counts(targets, old_word)

    if old_word:
        if total_matches > 0:
            st.info(
                f"Se encontraron **{total_matches}** coincidencia(s) en **{matching_samples}** imagen(es)."
            )
        else:
            st.warning(f"No se encontró la palabra exacta '{old_word}'.")

    if st.button(
        f"Reemplazar {total_matches} coincidencia(s)",
        type="primary",
        disabled=(total_matches == 0),
        use_container_width=True,
    ):
        samples_cnt, total_cnt = state.batch_replace_caption_word(targets, old_word, new_word)
        st.success(f"¡Se reemplazaron {total_cnt} coincidencia(s) en {samples_cnt} imagen(es)!")
        st.rerun()


def _render_append_form(run: IngestionRun, targets: list[DatasetSample]) -> None:
    word = st.text_input(
        "Palabra o frase a añadir al final",
        placeholder="ej. outdoors",
        key=f"append_word_{run.run_id}",
        help="Se salta las imágenes cuyo caption ya la contenga, sin importar mayúsculas "
        "ni en qué posición esté.",
    )

    pending, already = state.preview_append_counts(targets, word.strip())

    if word.strip():
        if pending:
            note = f"Se añadirá a **{pending}** imagen(es)."
            if already:
                note += f" **{already}** ya la tiene(n) y no se tocarán."
            st.info(note)
        else:
            st.warning("Todas las imágenes del alcance ya contienen esa palabra.")

    if st.button(
        f"Añadir a {pending} imagen(es)",
        type="primary",
        disabled=(pending == 0),
        use_container_width=True,
    ):
        updated = state.batch_append_caption_word(targets, word.strip())
        st.success(f"¡Se añadió '{word.strip()}' a {updated} imagen(es)!")
        st.rerun()


@st.dialog("Normalizar resolución")
def _render_normalize_dialog(run: IngestionRun, scoped: list[DatasetSample]) -> None:
    """Bring images to 1024 or 1280px on the longest side.

    Works on the action bar's scope, narrowed to the images the chosen limit changes: the
    ones above it, and the ones a tighter earlier limit shrank (rebuilt from the original).
    An image already at its best is not offered, since re-encoding it would cost quality
    and gain nothing.
    """
    side_key = state.normalize_side_key(run.run_id)
    if st.session_state.get(side_key) not in state.NORMALIZE_SIDES:
        st.session_state[side_key] = state.normalize_side(run)
    side = st.segmented_control(
        "Lado mayor",
        list(state.NORMALIZE_SIDES),
        required=True,
        format_func=lambda v: f"{v}px",
        key=side_key,
        help="1024 es la base de Krea 2 en local. 1280 es lo máximo que produce el pre-caché de "
        "Krea 2 (para entrenar a 1280², p. ej. en la 5090 remota).",
    )
    side = int(side or state.MAX_TRAINING_SIDE)
    st.write(
        f"Lleva el lado mayor de las imágenes a **{side}px** como máximo, conservando la "
        "proporción (filtro Lanczos, sin recortar). Los archivos originales no se tocan: "
        "las copias van a la carpeta del dataset y las imágenes pasan a apuntar ahí."
    )

    oversized = state.oversized_samples(scoped, side)
    recoverable = state.recoverable_samples(scoped, side)
    targets = oversized + recoverable
    if not targets:
        st.info("Ninguna imagen de este alcance cambia con este límite.")
        return

    parts = []
    if oversized:
        biggest = max(max(s.metrics.width, s.metrics.height) for s in oversized)
        parts.append(f"{len(oversized)} por encima de {side}px (lado mayor máximo: {biggest}px)")
    if recoverable:
        parts.append(f"{len(recoverable)} reducida(s) antes a menos de {side}px, que se rehacen "
                     "desde el original")
    st.caption(" · ".join(parts) + ".")
    with st.expander("Ver cuáles"):
        for sample in targets:
            st.caption(
                f"{Path(sample.image_path).name} · "
                f"{sample.metrics.width}×{sample.metrics.height}"
            )

    if st.button(
        f"Normalizar {len(targets)} imagen(es)",
        type="primary",
        use_container_width=True,
        key=f"btn_normalize_apply_{run.run_id}",
    ):
        with st.spinner("Redimensionando…"):
            outcomes = state.normalize_samples(run, targets, side)

        failed = [o for o in outcomes if o.error]
        resized = len(outcomes) - len(failed)
        message = f"{resized} imagen(es) normalizada(s) a {side}px."
        if failed:
            message += f" {len(failed)} fallaron: " + "; ".join(
                f"{o.filename} ({o.error})" for o in failed
            )
        st.session_state["append_message"] = message
        st.rerun()


_DROPZONE_CSS = """
<style>
/* El uploader sigue en el DOM (el script de arrastrar-y-soltar de toda la página lo
   usa como destino) pero ya no ocupa una fila: el botón «Añadir» es la entrada visible. */
[class*="st-key-curate_dropzone_"] {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    opacity: 0;
    pointer-events: none;
}
/* Tarjetas del grid: imagen 25 % más pequeña (centrada) y caption con fuente 10 % menor. */
[class*="st-key-zoomframe_gallery_"] {
    width: 82% !important;
    margin-inline: auto;
}
/* Tarjeta: esquinas suaves; excluida atenuada; seleccionada con borde de acento. */
[class*="st-key-card_"] {
    position: relative;
    border-radius: 12px !important;
    padding: 0.5rem !important;
    gap: 0.3rem !important;
    transition: opacity 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
}
[class*="st-key-card_"]:hover {
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
}
[class*="st-key-card_s0e1_"], [class*="st-key-card_s1e1_"] {
    opacity: 0.45;
}
[class*="st-key-card_s0e1_"]:hover, [class*="st-key-card_s1e1_"]:hover {
    opacity: 0.85;
}
[class*="st-key-card_s1"] {
    border: 2px solid #4b9eff !important;
    box-shadow: 0 0 0 3px rgba(75, 158, 255, 0.22);
}
/* Compactar: botones de la cabecera más bajos y sin margen extra en el nombre. */
[class*="st-key-card_"] button {
    min-height: 1.75rem;
}
[class*="st-key-card_"] [data-testid="stHtml"] {
    line-height: 1;
}
/* Controles flotando sobre la imagen: selección (arriba derecha) y excluir (arriba izquierda). */
[class*="st-key-cardsel_"], [class*="st-key-cardexc_"] {
    position: absolute;
    top: 0.4rem;
    z-index: 5;
    width: auto !important;
    padding: 0.15rem 0.3rem;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.62);
    backdrop-filter: blur(4px);
}
[class*="st-key-cardsel_"] { right: 0.4rem; }
[class*="st-key-cardexc_"] { left: 0.4rem; }
[class*="st-key-cardexc_"] button { min-height: 1.5rem; }
/* Barra de acciones: se queda fija arriba al desplazarse por el grid. Su clave no
   comparte prefijo con los botones de dentro, o el selector los alcanzaría a ellos. */
[class*="st-key-actionbar_"] {
    position: sticky;
    top: 3.75rem;
    z-index: 100;
    padding: 0.45rem 0.8rem;
    border: 1px solid rgba(75, 158, 255, 0.55);
    border-radius: 12px;
    background: rgba(30, 41, 59, 0.94);
    backdrop-filter: blur(6px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
}
.card-filename {
    font-size: 0.7rem;
    text-align: center;
    opacity: 0.6;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
[class*="st-key-caption_"] textarea {
    font-size: 0.9em !important;
    line-height: 1.5 !important;  /* 5 líneas ≈ 95px + padding → height=118 */
}
</style>
"""


def _dropzone_version_key(run_id: str) -> str:
    return f"curate_drop_version_{run_id}"


def _distinct_uploads(uploaded_files: list) -> list:
    """Drop repeats of the same file within one batch.

    The page-wide drop handler below hands a drop to the uploader twice (a synthetic
    `drop` event, then a fallback that assigns the input's files), and the uploader
    appends both. The two copies are the same name, size and bytes, so keying on that
    removes exactly them without needing to know which path fired.
    """
    seen: set[tuple[str, str]] = set()
    distinct = []
    for f in uploaded_files:
        key = (f.name, hashlib.sha1(f.getvalue()).hexdigest())
        if key not in seen:
            seen.add(key)
            distinct.append(f)
    return distinct


def _ingest_dropped_files(run: IngestionRun, uploaded_files: list) -> None:
    """Immediately integrate dropped/selected files into `run` just like Import, then rerun."""
    uploaded_files = _distinct_uploads(uploaded_files)
    st.session_state[_dropzone_version_key(run.run_id)] = (
        st.session_state.get(_dropzone_version_key(run.run_id), 0) + 1
    )

    with st.spinner("Integrando imagen(es) al paquete del dataset…"):
        added = state.append_images(run, uploaded_files)

    if not added:
        st.session_state["append_warning"] = (
            "No se añadió ninguna imagen nueva (formato no soportado o archivo sin imagen asociada)."
        )
        st.rerun()

    duplicates = sum(1 for s in added if s.is_duplicate)
    invalid = sum(1 for s in added if not s.is_valid)
    sample_names = [Path(s.image_path).name for s in added[:3]]
    preview_names = ", ".join(sample_names) + ("…" if len(added) > 3 else "")

    notes = [f"{len(added)} imagen(es) integrada(s) ({preview_names})"]
    if duplicates:
        notes.append(f"{duplicates} marcada(s) como duplicada(s)")
    if invalid:
        notes.append(f"{invalid} con errores de validación")

    st.session_state["append_message"] = " · ".join(notes) + "."
    st.rerun()


@st.dialog("Añadir imágenes")
def _render_append_dialog(run: IngestionRun) -> None:
    st.write(
        "Suelta o selecciona imágenes para integrarlas inmediatamente a este dataset. "
        "La curación ya hecha (exclusiones, captions editados) se conserva."
    )

    dialog_v = st.session_state.get(f"append_dialog_v_{run.run_id}", 0)
    uploaded_files = st.file_uploader(
        "Imágenes (PNG, JPG, WebP) y captions .txt opcionales",
        type=["png", "jpg", "jpeg", "webp", "txt"],
        accept_multiple_files=True,
        key=f"append_files_{run.run_id}_v{dialog_v}",
        label_visibility="collapsed",
    )

    if uploaded_files:
        st.session_state[f"append_dialog_v_{run.run_id}"] = dialog_v + 1
        _ingest_dropped_files(run, uploaded_files)


def render() -> None:
    run = state.active_run()
    if run is None:
        st.info("No dataset selected yet.")
        if st.button("Go to import", icon=":material/arrow_forward:"):
            st.switch_page(state.IMPORT_STEP)
        return

    if message := st.session_state.pop("append_message", None):
        st.toast(message, icon=":material/check_circle:")
        st.success(message)
    if warning_msg := st.session_state.pop("append_warning", None):
        st.warning(warning_msg)

    st.html(_DROPZONE_CSS)
    image_zoom.inject_styles()

    # Keyboard shortcut listener (F2) + Full-page drag-and-drop forwarding into Curate dropzone
    components.html(
        """
        <script>
        (function() {
            try {
                const parentWin = window.parent;
                const parentDoc = parentWin.document;

                if (parentWin._f2Handler) {
                    parentDoc.removeEventListener('keydown', parentWin._f2Handler, true);
                    parentWin.removeEventListener('keydown', parentWin._f2Handler, true);
                }

                parentWin._f2Handler = function(e) {
                    if (e.key === 'F2' || e.code === 'F2' || e.keyCode === 113) {
                        let btn = parentDoc.querySelector('[class*="st-key-btn_rename_"] button');
                        if (!btn) {
                            const buttons = Array.from(parentDoc.querySelectorAll('button'));
                            btn = buttons.find(b => {
                                const txt = (b.innerText || b.textContent || '').toLowerCase();
                                const aria = (b.getAttribute('aria-label') || '').toLowerCase();
                                return txt.includes('captions') || txt.includes('f2') || aria.includes('captions') || aria.includes('f2');
                            });
                        }
                        if (btn) {
                            e.preventDefault();
                            e.stopPropagation();
                            btn.click();
                            btn.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, view: parentWin }));
                        }
                    }
                };

                parentDoc.addEventListener('keydown', parentWin._f2Handler, true);
                parentWin.addEventListener('keydown', parentWin._f2Handler, true);

                // Clean up previous full-page drag-and-drop listeners if present
                if (parentWin._curateCleanupDnD) {
                    parentWin._curateCleanupDnD();
                }

                let dragDepth = 0;

                function getCurateDropzone() {
                    return parentDoc.querySelector('[class*="st-key-curate_dropzone_"] [data-testid="stFileUploaderDropzone"]');
                }

                function hasFiles(e) {
                    if (!e.dataTransfer || !e.dataTransfer.types) return false;
                    return Array.from(e.dataTransfer.types).includes('Files');
                }

                function ensureOverlay() {
                    let el = parentDoc.getElementById('fti-curate-drop-overlay');
                    if (!el) {
                        el = parentDoc.createElement('div');
                        el.id = 'fti-curate-drop-overlay';
                        el.style.cssText = [
                            'position: fixed',
                            'inset: 12px',
                            'z-index: 999999',
                            'display: none',
                            'align-items: center',
                            'justify-content: center',
                            'background: rgba(15, 23, 42, 0.58)',
                            'backdrop-filter: blur(3px)',
                            'border: 3px dashed #4b9eff',
                            'border-radius: 16px',
                            'pointer-events: none',
                            'color: #ffffff',
                            'font-family: system-ui, -apple-system, sans-serif',
                            'font-size: 1.25rem',
                            'font-weight: 600',
                            'box-shadow: 0 12px 40px rgba(0,0,0,0.35)'
                        ].join(';');
                        el.innerHTML = '<div style="padding: 1.2rem 2rem; background: rgba(30,41,59,0.92); border-radius: 12px; border: 1px solid rgba(75,158,255,0.5);">📥 Suelta tus imágenes aquí para integrarlas al dataset</div>';
                        parentDoc.body.appendChild(el);
                    }
                    return el;
                }

                function hideOverlay() {
                    dragDepth = 0;
                    const el = parentDoc.getElementById('fti-curate-drop-overlay');
                    if (el) el.style.display = 'none';
                }

                function onDragEnter(e) {
                    const dz = getCurateDropzone();
                    if (!dz || !hasFiles(e)) return;
                    dragDepth++;
                    if (!dz.contains(e.target)) {
                        ensureOverlay().style.display = 'flex';
                    }
                }

                function onDragOver(e) {
                    const dz = getCurateDropzone();
                    if (!dz || !hasFiles(e)) return;
                    if (!dz.contains(e.target)) {
                        e.preventDefault();
                        e.dataTransfer.dropEffect = 'copy';
                        ensureOverlay().style.display = 'flex';
                    } else {
                        hideOverlay();
                    }
                }

                function onDragLeave(e) {
                    if (!getCurateDropzone()) {
                        hideOverlay();
                        return;
                    }
                    dragDepth = Math.max(0, dragDepth - 1);
                    if (dragDepth === 0 || e.clientX <= 0 || e.clientY <= 0 ||
                        e.clientX >= parentWin.innerWidth || e.clientY >= parentWin.innerHeight) {
                        hideOverlay();
                    }
                }

                function onDrop(e) {
                    const dz = getCurateDropzone();
                    if (!dz || !hasFiles(e)) return;
                    hideOverlay();
                    // Let native Streamlit dropzone handle direct drops on itself
                    if (dz.contains(e.target)) return;

                    const files = e.dataTransfer.files;
                    if (!files || files.length === 0) return;

                    e.preventDefault();
                    e.stopPropagation();

                    const dt = new DataTransfer();
                    for (let i = 0; i < files.length; i++) {
                        dt.items.add(files[i]);
                    }

                    // Primary path: react-dropzone onDrop handler on Streamlit's dropzone
                    const dropEvt = new DragEvent('drop', {
                        bubbles: true,
                        cancelable: true,
                        dataTransfer: dt
                    });
                    dz.dispatchEvent(dropEvt);

                    // Fallback: assign to underlying file input if drop event was ignored
                    const input = dz.querySelector('input[type="file"]') ||
                                  parentDoc.querySelector('[class*="st-key-curate_dropzone_"] input[type="file"]');
                    if (input && (!input.files || input.files.length === 0)) {
                        try {
                            input.files = dt.files;
                            input.dispatchEvent(new Event('change', { bubbles: true }));
                        } catch (_) {}
                    }
                }

                parentDoc.addEventListener('dragenter', onDragEnter, true);
                parentDoc.addEventListener('dragover', onDragOver, true);
                parentDoc.addEventListener('dragleave', onDragLeave, true);
                parentDoc.addEventListener('drop', onDrop, true);

                parentWin._curateCleanupDnD = function() {
                    parentDoc.removeEventListener('dragenter', onDragEnter, true);
                    parentDoc.removeEventListener('dragover', onDragOver, true);
                    parentDoc.removeEventListener('dragleave', onDragLeave, true);
                    parentDoc.removeEventListener('drop', onDrop, true);
                    hideOverlay();
                };
            } catch (err) {
                console.error('Error attaching Curate listeners:', err);
            }
        })();
        </script>
        """,
        height=0,
        width=0,
    )

    trigger = run.concept.trigger_word
    side = state.normalize_side(run)
    counts = {name: sum(1 for s in run.concept.samples if test(s, trigger, side)) for name, test in FILTERS.items()}
    hide_key = f"gallery_hide_text_{run.run_id}"
    filter_key = f"gallery_filter_{run.run_id}"

    # A filter asked for by the next-step banner or a status shortcut. It is applied here,
    # before the filter widget exists, because Streamlit only lets a widget's key be
    # written while that widget has not yet been created on this run.
    requested = st.session_state.pop(_pending_filter_key(run.run_id), None)
    if requested in FILTERS:
        st.session_state[filter_key] = requested

    toolbar = st.container(horizontal=True, vertical_alignment="center")
    with toolbar:
        chosen_filter = st.segmented_control(
            "Show",
            list(FILTERS),
            default="Active",
            required=True,
            format_func=lambda name: f"{name} {counts[name]}",
            label_visibility="collapsed",
            key=filter_key,
        )

    samples = [s for s in run.concept.samples if FILTERS[chosen_filter](s, trigger, side)]

    # How the grid looks lives here; what acts on the images lives in the action bar below.
    # Both must run before the grid: selecting writes the checkboxes' session keys, which
    # Streamlit only allows while those widgets do not yet exist on this run.
    with toolbar:
        hide_text = bool(st.session_state.get(hide_key, False))
        if st.button(
            "",
            icon=":material/visibility_off:" if hide_text else ":material/visibility:",
            type="primary" if hide_text else "tertiary",
            help="Mostrar las cajas de texto" if hide_text else "Ocultar las cajas de texto de todas las imágenes",
            key=f"btn_hide_text_{run.run_id}",
        ):
            st.session_state[hide_key] = not hide_text
            st.rerun()

        with st.popover("", icon=":material/tune:", help="View options"):
            columns_per_row = st.select_slider(
                "Columns", options=[2, 3, 4, 5, 6], value=4, key=f"gallery_cols_{run.run_id}"
            )

        if st.button(
            "Añadir",
            icon=":material/add_photo_alternate:",
            type="secondary",
            help="Añadir imágenes a este dataset sin perder la curación (también puedes "
            "soltarlas en cualquier parte de esta pantalla)",
            key=f"btn_append_{run.run_id}",
        ):
            _render_append_dialog(run)

    drop_v = st.session_state.get(_dropzone_version_key(run.run_id), 0)
    dropped_files = st.file_uploader(
        "Arrastra y suelta imágenes en cualquier parte de Curate para integrarlas al paquete",
        type=["png", "jpg", "jpeg", "webp", "txt"],
        accept_multiple_files=True,
        key=f"curate_dropzone_{run.run_id}_v{drop_v}",
        label_visibility="collapsed",
    )
    if dropped_files:
        _ingest_dropped_files(run, dropped_files)

    if run.concept.samples:
        _render_next_step(run, counts)
        _render_action_bar(run, samples)

    # After the toolbar, not before it: a filter matching nothing is exactly when
    # adding images is most likely to be what the user wants.
    if not samples:
        if not run.concept.samples:
            st.info("Este dataset aún no tiene imágenes. Suelta tus imágenes arriba o en cualquier parte de esta pantalla para importarlas.")
        else:
            st.caption(f"No images match '{chosen_filter}'.")
        return

    thumbnail_size = state.thumbnail_size_for_columns(columns_per_row)
    for row_start in range(0, len(samples), columns_per_row):
        row = samples[row_start : row_start + columns_per_row]
        for column, sample in zip(st.columns(columns_per_row), row):
            with column:
                _render_card(sample, run, thumbnail_size, hide_text)


def _pending_filter_key(run_id: str) -> str:
    return f"gallery_filter_pending_{run_id}"


def _show_filter(run_id: str, name: str) -> None:
    """Ask for `name` to be the active filter on the next run, then rerun."""
    st.session_state[_pending_filter_key(run_id)] = name
    st.rerun()


def _render_next_step(run: IngestionRun, counts: dict[str, int]) -> None:
    """The one thing most worth doing now, with its button.

    Follows the dataset instead of staying where it was left: captions first, then size,
    then the two that need a judgement. When none is left it points at the next page, so
    finishing curation and moving on are the same screen.
    """
    step = flow.next_step(
        no_caption=counts["No caption"],
        oversized=counts["Oversized"],
        duplicates=counts["Duplicates"],
        invalid=counts["Invalid"],
    )
    trigger = run.concept.trigger_word
    active = [s for s in run.concept.samples if not s.is_excluded]

    with st.container(horizontal=True, vertical_alignment="center", key=f"nextstep_{run.run_id}"):
        if step.key == flow.STEP_CAPTION:
            st.markdown(f":material/edit_note: **{step.count}** imagen(es) sin caption.")
            if st.button(
                f"Recaption {step.count}", icon=":material/auto_awesome:", type="primary",
                key=f"nextstep_go_{run.run_id}",
                disabled=state.is_training_active(),
                help="Abre el recaption sobre las imágenes sin caption.",
            ):
                targets = [s for s in active if quality.describes_nothing(s.caption, trigger)]
                st.session_state[_pending_filter_key(run.run_id)] = "No caption"
                recaption_panel.open_dialog(run, targets)
        elif step.key == flow.STEP_NORMALIZE:
            st.markdown(
                f":material/photo_size_select_large: **{step.count}** imagen(es) por encima de "
                f"{state.normalize_side(run)}px."
            )
            if st.button(
                f"Normalizar {step.count}", icon=":material/photo_size_select_large:",
                type="primary", key=f"nextstep_go_{run.run_id}",
                help=f"Reduce el lado mayor a {state.normalize_side(run)}px, sin tocar los originales.",
            ):
                st.session_state[_pending_filter_key(run.run_id)] = "Oversized"
                _render_normalize_dialog(run, active)
        elif step.key == flow.STEP_DUPLICATES:
            st.markdown(f":material/content_copy: **{step.count}** imagen(es) marcadas como duplicadas.")
            if st.button("Ver duplicadas", icon=":material/visibility:", type="primary",
                         key=f"nextstep_go_{run.run_id}"):
                _show_filter(run.run_id, "Duplicates")
            if st.button("Resolver en Quality", icon=":material/arrow_forward:", type="tertiary",
                         key=f"nextstep_quality_{run.run_id}",
                         help="Quality agrupa los duplicados y deja una imagen por grupo."):
                st.switch_page(state.QUALITY_STEP)
        elif step.key == flow.STEP_INVALID:
            st.markdown(f":material/error: **{step.count}** imagen(es) con errores de validación.")
            if st.button("Ver inválidas", icon=":material/visibility:", type="primary",
                         key=f"nextstep_go_{run.run_id}"):
                _show_filter(run.run_id, "Invalid")
        else:
            st.markdown(
                f":material/check_circle: **{len(active)}** imágenes activas, todas con caption y "
                "dentro del tamaño."
            )
            if st.button("Continuar a Quality", icon=":material/arrow_forward:", type="primary",
                         key=f"nextstep_go_{run.run_id}"):
                st.switch_page(state.QUALITY_STEP)


_SCOPE_LABELS = {
    flow.SCOPE_SELECTED: "Seleccionadas",
    flow.SCOPE_SHOWN: "Mostradas",
    flow.SCOPE_ALL: "Todas",
}


def _render_action_bar(run: IngestionRun, visible: list[DatasetSample]) -> None:
    """Every batch verb, always drawn, over one scope.

    Before, the verbs appeared only once something was selected (or, for Normalizar, only
    when an image was oversized) and each dialog asked for its own scope, so the main
    actions were invisible until a hidden condition held. Here they are always on screen;
    one that has nothing to do is disabled and its tooltip says why. The scope —
    selected, shown, or all — is chosen once, above them.

    Runs before the grid: the selection buttons write the checkboxes' session keys, which
    Streamlit only allows while those widgets do not yet exist on this run.
    """
    selected = state.selected_samples(run)
    selected_ids = {s.sample_id for s in selected}

    # Follow the selection (first tick -> "Seleccionadas", last cleared -> "Mostradas")
    # without overriding a scope the operator picked. Written before the radio exists.
    scope_key = f"curate_scope_{run.run_id}"
    count_key = f"curate_selected_count_{run.run_id}"
    previous = st.session_state.get(count_key, 0)
    st.session_state[scope_key] = flow.scope_after_selection_change(
        st.session_state.get(scope_key, flow.default_scope(len(selected))),
        previous, len(selected),
    )
    st.session_state[count_key] = len(selected)

    groups = {
        flow.SCOPE_SELECTED: selected,
        flow.SCOPE_SHOWN: visible,
        flow.SCOPE_ALL: run.concept.samples,
    }

    with st.container(key=f"actionbar_{run.run_id}"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Aplicar a**")
            scope = st.radio(
                "Aplicar a",
                list(groups),
                horizontal=True,
                label_visibility="collapsed",
                format_func=lambda key: f"{_SCOPE_LABELS[key]} {len(groups[key])}",
                key=scope_key,
            )
            if st.button("Todo", type="tertiary", icon=":material/select_all:",
                         help="Seleccionar todas las imágenes mostradas",
                         key=f"selbar_all_{run.run_id}"):
                state.set_selection(run.run_id, visible, True)
                st.rerun()
            if st.button("Invertir", type="tertiary", icon=":material/flip:",
                         help="Invertir la selección entre las imágenes mostradas",
                         key=f"selbar_invert_{run.run_id}"):
                state.set_selection(run.run_id, [s for s in visible if s.sample_id not in selected_ids], True)
                state.set_selection(run.run_id, [s for s in visible if s.sample_id in selected_ids], False)
                st.rerun()
            if st.button("Limpiar", type="tertiary", icon=":material/close:",
                         disabled=not selected, help="Quitar la selección",
                         key=f"selbar_clear_{run.run_id}"):
                state.set_selection(run.run_id, run.concept.samples, False)
                st.rerun()

        targets = flow.resolve_scope(
            scope, selected=groups[flow.SCOPE_SELECTED],
            shown=groups[flow.SCOPE_SHOWN], everything=groups[flow.SCOPE_ALL],
        )
        live = [s for s in targets if not s.is_excluded]
        to_restore = [s for s in targets if s.is_excluded]
        side = state.normalize_side(run)
        oversized = state.normalization_candidates(live, side)
        # The dialog is where the limit is changed, so it opens whenever any limit would change
        # something: a run already at 1024 has nothing to do at 1024 but plenty at 1280.
        normalizable = bool(oversized) or any(
            state.normalization_candidates(live, other) for other in state.NORMALIZE_SIDES if other != side
        )
        with_history = state.samples_with_caption_history(targets)
        none_in_scope = "No hay imágenes en este alcance."

        def finish() -> None:
            # A selection that was just acted on is done with; a scope of "shown" or
            # "all" has no ticks to clear.
            if scope == flow.SCOPE_SELECTED:
                state.set_selection(run.run_id, selected, False)
            st.rerun()

        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button(
                f"Excluir {len(live)}" if live else "Excluir", icon=":material/block:",
                disabled=not live,
                help="Dejar estas imágenes fuera del dataset" if live else none_in_scope,
                key=f"selbar_exclude_{run.run_id}",
            ):
                state.set_excluded([s.sample_id for s in live], True)
                finish()

            if st.button(
                f"Restaurar {len(to_restore)}" if to_restore else "Restaurar", icon=":material/undo:",
                disabled=not to_restore,
                help="Devolver estas imágenes al dataset" if to_restore else "Ninguna de estas imágenes está excluida.",
                key=f"selbar_restore_{run.run_id}",
            ):
                state.set_excluded([s.sample_id for s in to_restore], False)
                finish()

            recaption_panel.render_action(run, live)

            # The F2 handler finds this button by key, so keep the key.
            if st.button(
                "Editar texto", icon=":material/find_replace:", disabled=not targets,
                help="Reemplazar o añadir una palabra en los captions (F2)" if targets else none_in_scope,
                key=f"btn_rename_{run.run_id}",
            ):
                _render_caption_dialog(run, targets)

            if st.button(
                f"Normalizar {len(oversized)}" if oversized else "Normalizar",
                icon=":material/photo_size_select_large:", disabled=not normalizable,
                help=(
                    f"Llevar a {side}px el lado mayor de estas imágenes (otro límite se elige en el diálogo)"
                    if oversized else
                    f"Nada cambia a {side}px; elige otro límite en el diálogo"
                    if normalizable else
                    "Ninguna de estas imágenes cambia con ningún límite."
                ),
                key=f"btn_normalize_{run.run_id}",
            ):
                _render_normalize_dialog(run, live)

            if st.button(
                f"Deshacer caption {len(with_history)}" if with_history else "Deshacer caption",
                icon=":material/history:", disabled=not with_history,
                help=(
                    "Devuelve el caption anterior a la última reescritura de IA. Pulsarlo otra "
                    "vez la repone."
                    if with_history else "Ninguna de estas imágenes tiene un caption reescrito."
                ),
                key=f"btn_undo_caption_{run.run_id}",
            ):
                changed = state.undo_last_caption_change(with_history)
                st.session_state["append_message"] = f"{changed} caption(s) devuelto(s) a su versión anterior."
                st.rerun()


def _render_card(
    sample: DatasetSample, run: IngestionRun, thumbnail_size: int, hide_text: bool = False
) -> None:
    # The flags live in the container's key so CSS can style the card by state
    # (selected = accent border, excluded = dimmed). Containers hold no state of
    # their own, so a key that changes with the flags costs nothing.
    selected = bool(st.session_state.get(state.selection_key(run.run_id, sample.sample_id)))
    card_key = f"card_s{int(selected)}e{int(sample.is_excluded)}_{run.run_id}_{sample.sample_id}"
    with st.container(border=True, key=card_key):
        _render_card_body(sample, run, thumbnail_size, hide_text)


def _render_card_body(
    sample: DatasetSample, run: IngestionRun, thumbnail_size: int, hide_text: bool = False
) -> None:
    # First in the card but taken out of the flow by CSS (`st-key-cardsel_`): it
    # floats over the image's top-right corner, where selection checkboxes live.
    with st.container(key=f"cardsel_{run.run_id}_{sample.sample_id}"):
        st.checkbox(
            Path(sample.image_path).name,
            key=state.selection_key(run.run_id, sample.sample_id),
            help="Seleccionar",
            label_visibility="collapsed",
        )

    # Excluir/restaurar: también flotante, en la esquina superior izquierda.
    excluded = sample.is_excluded
    with st.container(key=f"cardexc_{run.run_id}_{sample.sample_id}"):
        if st.button(
            "",
            icon=":material/undo:" if excluded else ":material/block:",
            type="tertiary",
            help="Restore into the dataset" if excluded else "Exclude from the dataset",
            key=f"toggle_{run.run_id}_{sample.sample_id}",
        ):
            state.set_excluded([sample.sample_id], not excluded)
            st.rerun()

    image_zoom.clickable_thumbnail(
        sample.image_path,
        f"gallery_{run.run_id}_{sample.sample_id}",
        sample=sample,
        run_id=run.run_id,
        tooltip=Path(sample.image_path).name,
        size=thumbnail_size,
    )

    # Tamaño/estado centrado bajo la imagen.
    with st.container(horizontal=True, horizontal_alignment="center", vertical_alignment="center"):
        label, color = _status_badge(sample)
        st.badge(label, color=color)

    if not hide_text:
        caption_key = state.caption_widget_key(run.run_id, sample.sample_id)
        st.text_area(
            "Caption",
            value=sample.caption,
            key=caption_key,
            height=118,
            label_visibility="collapsed",
            on_change=state.persist_caption,
            args=(sample.sample_id, caption_key),
        )

    if not sample.is_valid:
        st.caption("⚠️ " + "; ".join(sample.validation_errors))

    # Nombre al pie: una sola línea, fuente pequeña, con puntos suspensivos si no cabe.
    filename = html.escape(Path(sample.image_path).name)
    st.html(f'<div class="card-filename" title="{filename}">{filename}</div>')


def _status_badge(sample: DatasetSample) -> tuple[str, str]:
    if sample.is_excluded:
        return "excluded", "gray"
    if sample.is_duplicate:
        return "duplicate", "orange"
    if not sample.is_valid:
        return _status(sample), "red"
    return _status(sample), "green"


def _status(sample: DatasetSample) -> str:
    if sample.is_excluded:
        return "excluded"
    if sample.is_duplicate:
        return "duplicate"
    return f"{sample.metrics.width}×{sample.metrics.height}"

"""What else is holding the GPU, with a button to close one — only when asked.

Nothing here runs by itself: the list is read when the page renders, and a process is
signalled only after the operator clicks its button and confirms. The hub's own jobs are
listed but not closable here; "Stop & Release GPU" stops those, and it is the path that
leaves a resumable checkpoint behind.
"""

from __future__ import annotations

from collections.abc import Iterable

import streamlit as st

from feature_pipeline.infrastructure import gpu_processes

_PENDING_KEY = "gpu_kill_pending_pid"
_FORCE_KEY = "gpu_kill_force_pid"
_NOTICE_KEY = "gpu_kill_notice"


def _gib(mib: int) -> str:
    return f"{mib / gpu_processes.MIB_PER_GIB:.1f} GiB"


def _clear_pending() -> None:
    st.session_state.pop(_PENDING_KEY, None)
    st.session_state.pop(_FORCE_KEY, None)


def _ask(pid: int) -> None:
    st.session_state[_PENDING_KEY] = pid
    st.session_state.pop(_FORCE_KEY, None)
    st.session_state.pop(_NOTICE_KEY, None)


def _confirm(pid: int, name: str, hub_pids: tuple[int, ...], *, force: bool) -> None:
    result = gpu_processes.terminate(pid, hub_pids=hub_pids, force=force)
    outcome = result.outcome
    if outcome == gpu_processes.TerminateOutcome.STILL_RUNNING:
        st.session_state[_PENDING_KEY] = pid
        st.session_state[_FORCE_KEY] = pid
        st.session_state[_NOTICE_KEY] = ("warning", f"{name} (PID {pid}): {result.detail}")
        return
    _clear_pending()
    if outcome == gpu_processes.TerminateOutcome.ENDED:
        st.session_state[_NOTICE_KEY] = ("success", f"{name} (PID {pid}) se cerró.")
    else:
        st.session_state[_NOTICE_KEY] = ("warning", f"{name} (PID {pid}): {result.detail}")


def render(hub_pids: Iterable[int] = ()) -> None:
    hub = tuple(hub_pids)
    status = gpu_processes.read_gpu_status(hub_pids=hub)

    if not status.available:
        with st.expander("GPU: no se pudo leer", icon=":material/memory:"):
            st.caption(status.error or "Sin datos de la GPU.")
        return

    label = (
        f"GPU: {_gib(status.free_mib)} libres de {_gib(status.total_mib)}"
        f" · {len(status.processes)} proceso{'s' if len(status.processes) != 1 else ''}"
    )
    with st.expander(label, icon=":material/memory:"):
        notice = st.session_state.get(_NOTICE_KEY)
        if notice:
            kind, message = notice
            (st.success if kind == "success" else st.warning)(message)

        st.caption(
            "Solo se listan los procesos de cómputo; un escritorio o navegador con "
            "aceleración también gasta memoria y no sale aquí, así que guíate por lo libre. "
            "Nada se cierra sin que lo pidas."
        )
        if not status.processes:
            st.caption("Ningún proceso está usando la GPU.")

        pending = st.session_state.get(_PENDING_KEY)
        forcing = st.session_state.get(_FORCE_KEY)
        for process in status.processes:
            pid_col, name_col, mem_col, act_col = st.columns([1, 5, 1.5, 2], vertical_alignment="center")
            pid_col.markdown(f"`{process.pid}`")
            name_col.markdown(f"**{process.name}**")
            if process.command:
                name_col.caption(process.command[:140])
            mem_col.markdown(_gib(process.used_mib))

            if not process.can_terminate:
                act_col.button(
                    "Cerrar", key=f"gpu_kill_{process.pid}", disabled=True,
                    help=process.protected_reason,
                )
                continue
            if pending == process.pid:
                with act_col:
                    is_force = forcing == process.pid
                    st.button(
                        "Forzar (SIGKILL)" if is_force else "Confirmar cierre",
                        key=f"gpu_kill_confirm_{process.pid}", type="primary",
                        on_click=_confirm, args=(process.pid, process.name, hub),
                        kwargs={"force": is_force},
                    )
                    st.button(
                        "Cancelar", key=f"gpu_kill_cancel_{process.pid}",
                        on_click=_clear_pending,
                    )
            else:
                act_col.button(
                    "Cerrar", key=f"gpu_kill_{process.pid}", icon=":material/close:",
                    on_click=_ask, args=(process.pid,),
                    help="Pide al proceso que termine (SIGTERM). Pedirá confirmación.",
                )

        st.button("Actualizar", key="gpu_panel_refresh", icon=":material/refresh:")

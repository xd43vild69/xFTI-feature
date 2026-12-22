"""Vault page: create, unlock, lock, and move the image folders into it.

Creating it is a three-step flow, because a mistyped password would lose every image:
1. the password, typed twice;
2. the master key, shown once and pasted back from wherever it was saved (proof it was);
3. a real unlock with the password, typed a third time.
Only after the third step is the vault marked verified, and only then can a folder be
moved in. Until then it holds nothing, so abandoning it costs nothing.
"""

import streamlit as st

from feature_pipeline.infrastructure import vault
from feature_pipeline.infrastructure.vault import VaultError, VaultState

WIZARD_KEY = "vault_wizard_master_key"  # in memory only, until confirmed
WIZARD_TEST = "vault_wizard_test"


def _paths() -> vault.VaultPaths:
    return vault.vault_paths()


def current_state() -> VaultState:
    return vault.status(_paths())


def render() -> None:
    st.header("🔐 Bóveda de imágenes")
    paths = _paths()
    state = vault.status(paths)

    if WIZARD_KEY in st.session_state:
        _confirm_master_key(paths, state)
    elif st.session_state.get(WIZARD_TEST) and state is VaultState.LOCKED:
        _first_unlock(paths)
    elif state is VaultState.UNAVAILABLE:
        _not_installed()
    elif state is VaultState.NONE:
        _create(paths)
    elif state is VaultState.LOCKED:
        _unlock(paths)
    elif state is VaultState.UNVERIFIED:
        _finish_verification(paths)
    else:
        _open(paths)


def render_lock_button() -> None:
    """Sidebar control, shown on every page while the vault is open."""
    if vault.status(_paths()) is not VaultState.OPEN:
        return
    with st.sidebar:
        st.caption("🔓 Bóveda desbloqueada")
        if st.button("🔒 Bloquear bóveda", width="stretch"):
            _lock(_paths())


def _lock(paths: vault.VaultPaths) -> None:
    try:
        vault.lock(paths)
    except VaultError as e:
        st.error(str(e))
        return
    st.rerun()


# ── States ───────────────────────────────────────────────────────────────────


def _not_installed() -> None:
    st.info("La bóveda usa **gocryptfs**, que no está instalado. Instálalo y recarga la página:")
    st.code("sudo apt install gocryptfs", language="bash")


def _create(paths: vault.VaultPaths) -> None:
    st.write(
        "Cifra las imágenes y todo lo que permite reconstruirlas. Mientras esté bloqueada, "
        "en el disco solo hay datos cifrados, también para Linux. Los LoRAs y el modelo quedan fuera."
    )
    st.markdown("\n".join(f"- {f.label}: `{f.source}`" for f in vault.data_folders()))
    st.warning(
        "**No hay forma de recuperar los datos sin la contraseña o la master key.** "
        "Por eso la creación tiene tres pasos de comprobación, y no se mueve ninguna imagen "
        "hasta completarlos."
    )
    st.subheader("Paso 1 de 3 · Contraseña")
    with st.form("vault_create", clear_on_submit=True):
        password = st.text_input("Contraseña", type="password",
                                 help=f"Al menos {vault.MIN_PASSWORD_LENGTH} caracteres. Una frase de "
                                      "varias palabras es más fácil de recordar y más segura.")
        confirmation = st.text_input("Repite la contraseña", type="password")
        understood = st.checkbox("Entiendo que si pierdo la contraseña y la master key, pierdo las imágenes.")
        submitted = st.form_submit_button("Crear bóveda", type="primary")
    if not submitted:
        return
    problems = vault.password_problems(password, confirmation)
    if not understood:
        problems.append("Marca la casilla para confirmar que lo entiendes.")
    if problems:
        for p in problems:
            st.error(p)
        return
    try:
        key = vault.create(paths, password)
    except VaultError as e:
        st.error(str(e))
        return
    st.session_state[WIZARD_KEY] = key
    st.rerun()


def _confirm_master_key(paths: vault.VaultPaths, state: VaultState) -> None:
    key = st.session_state[WIZARD_KEY]
    st.subheader("Paso 2 de 3 · Master key")
    st.write(
        "Es la llave de repuesto: abre la bóveda aunque olvides la contraseña. **Solo se muestra ahora.** "
        "Guárdala en tu gestor de contraseñas o escríbela en papel, fuera de este equipo."
    )
    st.code(vault.format_master_key(key), language=None)
    with st.form("vault_confirm_key", clear_on_submit=True):
        pasted = st.text_input("Pega aquí la master key desde donde la guardaste",
                               help="Cópiala desde tu gestor de contraseñas, no desde esta página: así "
                                    "compruebas que quedó bien guardada. Guiones y espacios dan igual.")
        submitted = st.form_submit_button("Comprobar", type="primary")
    if submitted:
        if vault.normalize_master_key(pasted) != key:
            st.error("No coincide. Revisa la copia que guardaste y vuelve a pegarla.")
            return
        del st.session_state[WIZARD_KEY]
        if state is VaultState.UNVERIFIED:  # already open with the password: that step is done
            vault.mark_verified(paths)
            st.success("Bóveda verificada.")
        else:
            st.session_state[WIZARD_TEST] = True
        st.rerun()
    if vault.can_discard(paths) and state is VaultState.LOCKED:
        with st.expander("Empezar de nuevo"):
            st.write("La bóveda aún está vacía: descartarla no pierde nada.")
            if st.button("Descartar y volver al paso 1"):
                del st.session_state[WIZARD_KEY]
                vault.discard(paths)
                st.rerun()


def _first_unlock(paths: vault.VaultPaths) -> None:
    st.subheader("Paso 3 de 3 · Abrirla con la contraseña")
    st.write("Escribe la contraseña una vez más. Esta vez abre la bóveda de verdad: si funciona, "
             "sabes que es la correcta.")
    password = _password_form("vault_first_unlock", "Abrir bóveda")
    if password is None:
        return
    try:
        vault.unlock(paths, password)
    except VaultError as e:
        st.error(f"{e} No pasa nada: la bóveda sigue vacía. Inténtalo otra vez, o descártala y empieza de nuevo.")
        _discard_option(paths)
        return
    vault.mark_verified(paths)
    del st.session_state[WIZARD_TEST]
    st.rerun()


def _unlock(paths: vault.VaultPaths) -> None:
    st.write("Las imágenes están cifradas. Escribe la contraseña para trabajar con ellas.")
    password = _password_form("vault_unlock", "Desbloquear")
    if password is not None:
        try:
            vault.unlock(paths, password)
        except VaultError as e:
            st.error(str(e))
        else:
            st.rerun()
    with st.expander("¿Olvidaste la contraseña? Usa la master key"):
        with st.form("vault_unlock_key", clear_on_submit=True):
            key = st.text_input("Master key", type="password")
            submitted = st.form_submit_button("Desbloquear con la master key")
        if submitted:
            try:
                vault.unlock_with_master_key(paths, key)
            except VaultError as e:
                st.error(str(e))
            else:
                st.rerun()
    _discard_option(paths)


def _finish_verification(paths: vault.VaultPaths) -> None:
    st.warning("La contraseña funciona, pero la creación quedó a medias: falta confirmar que guardaste "
               "la master key. Hasta entonces no se puede mover ninguna imagen a la bóveda.")
    password = _password_form("vault_show_key", "Mostrar la master key")
    if password is None:
        return
    try:
        st.session_state[WIZARD_KEY] = vault.master_key(paths, password)
    except VaultError as e:
        st.error(str(e))
        return
    st.rerun()


def _open(paths: vault.VaultPaths) -> None:
    st.success(f"🔓 Desbloqueada en `{paths.mount}`. Bloquéala al terminar.")
    if st.button("🔒 Bloquear bóveda", type="primary"):
        _lock(paths)

    st.subheader("Carpetas")
    st.caption("Mover copia la carpeta a la bóveda, comprueba que llegó completa y solo entonces borra "
               "el original, que queda como un enlace. xFTI sigue usando las mismas rutas.")
    for folder in vault.data_folders():
        cols = st.columns([3, 2, 2], vertical_alignment="center")
        cols[0].markdown(f"**{folder.label}**  \n`{folder.source}`")
        if vault.in_vault(folder, paths):
            cols[1].markdown("🔐 En la bóveda")
            continue
        cols[1].markdown(f"⚠️ En claro · {_human_size(vault.folder_size(folder))}"
                         if folder.source.exists() else "Aún no existe")
        if cols[2].button("Mover a la bóveda", key=f"vault_move_{folder.name}"):
            with st.spinner(f"Moviendo {folder.label}…"):
                try:
                    vault.move_into_vault(folder, paths)
                except (VaultError, OSError) as e:
                    st.error(str(e))
                    return
            st.rerun()

    st.info("Las carpetas que importas **desde carpeta** no se copian a xFTI: guárdalas dentro de "
            f"`{paths.mount}` para que también queden cifradas.")
    with st.expander("Ver la master key otra vez"):
        password = _password_form("vault_reveal_key", "Mostrar")
        if password is not None:
            try:
                st.code(vault.format_master_key(vault.master_key(paths, password)), language=None)
            except VaultError as e:
                st.error(str(e))


# ── Helpers ──────────────────────────────────────────────────────────────────


def _human_size(size: int) -> str:
    for unit, factor in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if size >= factor:
            return f"{size / factor:.1f} {unit}"
    return f"{size} B"


def _password_form(key: str, label: str) -> str | None:
    with st.form(key, clear_on_submit=True):
        password = st.text_input("Contraseña", type="password")
        submitted = st.form_submit_button(label, type="primary")
    return password if submitted and password else None


def _discard_option(paths: vault.VaultPaths) -> None:
    if not vault.can_discard(paths):
        return
    with st.expander("Descartar esta bóveda vacía"):
        st.write("Aún no tiene ningún archivo, así que descartarla no pierde nada. Después podrás crear otra.")
        if st.button("Descartar"):
            st.session_state.pop(WIZARD_KEY, None)
            st.session_state.pop(WIZARD_TEST, None)
            vault.discard(paths)
            st.rerun()

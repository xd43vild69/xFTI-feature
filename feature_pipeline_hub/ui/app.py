"""Streamlit entry point: FTI Feature Pipeline Hub.

The dataset curation flow is sequential — import, curate, check quality, export,
train — so the steps are pages of a top navigation rather than free-floating
tabs. The body of this script runs before the selected page, which is what puts
the context bar on every step without repeating it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import state
import streamlit as st
from components import context_bar, vault_panel

from feature_pipeline.infrastructure.vault import VaultState

st.set_page_config(
    page_title="FTI Feature Pipeline Hub",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/xd43vild69/xFTI-feature",
        "Report a bug": "https://github.com/xd43vild69/xFTI-feature/issues",
        "About": "Feature Pipeline Hub — end-to-end LoRA training dataset curation & training execution",
    },
)

# Streamlit's wide layout pads the page with `wideSidePadding` (5rem) per side, 8rem
# on top under a top nav, and 10rem below. All of it is rem, so raising baseFontSize
# in config.toml grew those margins along with the text: at 20px that is 100px of
# dead space each side. There is no theme option for it, hence the override.
_LAYOUT_CSS = """
<style>
[data-testid="stMainBlockContainer"] {
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
    padding-top: 4.5rem !important;
    padding-bottom: 3rem !important;
}
</style>
"""
st.html(_LAYOUT_CSS)

# A created vault that is locked (or still being set up) is the only page there is: the
# images are not readable, so no step could work, and none may write beside the vault.
if vault_panel.current_state() in (VaultState.LOCKED, VaultState.UNVERIFIED):
    st.navigation([st.Page(state.VAULT_STEP, title="🔒 Bóveda", default=True)], position="top").run()
    st.stop()

context_bar.render()
vault_panel.render_lock_button()

st.navigation(
    [
        st.Page(state.OBSERVABILITY_STEP, title="📊 Metrics"),
        st.Page(state.IMPORT_STEP, title="1 · Import", default=True),
        st.Page(state.CURATE_STEP, title="2 · Curate"),
        st.Page(state.QUALITY_STEP, title="3 · Quality"),
        st.Page(state.TRAIN_STEP, title="4 · Train"),
        st.Page(state.SETTINGS_STEP, title="⚙️ Settings"),
        st.Page(state.VAULT_STEP, title="🔐 Bóveda"),
    ],
    position="top",
).run()

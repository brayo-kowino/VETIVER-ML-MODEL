import logging
import os
import streamlit as st

import config
from services.model_service import load_catboost
from ui.sidebar import render_sidebar
from ui.state import init_session_state
from ui.styles import load_css
from ui.tab_assessment import render_tab_assessment
from ui.tab_chat import render_tab_chat
from ui.tab_corridor import render_tab_corridor

# ── Logging Configuration ──────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("vetilab")
logging.getLogger("httpx").setLevel(logging.WARNING)

# ── 1. Page Configuration ──────────────────────────────
st.set_page_config(
    page_title="VetiLab",
    page_icon=":material/science:",
    layout="wide",
    initial_sidebar_state="auto",
)

# ── 2. Load Modular Design System & Styles ─────────────
load_css("static/styles.css")
init_session_state()

model_mtime = os.path.getmtime(config.MODEL_PATH) if os.path.exists(config.MODEL_PATH) else 0.0
hotspot_file = os.path.join(config.DATA_DIR, "regional_hotspots.json")
hotspot_mtime = os.path.getmtime(hotspot_file) if os.path.exists(hotspot_file) else 0.0
cb_model = load_catboost(model_mtime)

# ── 3. Navigation Tabs & Workspace Routing ─────────────
tab1, tab2, tab3 = st.tabs([
    ":material/analytics: Site Assessment",
    ":material/map: 3D GIS Studio",
    ":material/forum: Field & Literature Assistant",
], key="active_workspace_tab", on_change="rerun")

if tab3.open:
    # Keep the chat composer at the page level so Streamlit docks it cleanly at the bottom.
    render_tab_chat(tab3)
else:
    render_sidebar(cb_model)

    if tab1.open:
        with tab1:
            render_tab_assessment(cb_model=cb_model, hotspot_mtime=hotspot_mtime)
    elif tab2.open:
        with tab2:
            render_tab_corridor(cb_model=cb_model, hotspot_mtime=hotspot_mtime)
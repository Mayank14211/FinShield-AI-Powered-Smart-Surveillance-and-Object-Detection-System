"""Streamlit entry point for the local, synthetic counter demonstration."""
import logging
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from finshield.dashboard.examples import Examples
from finshield.dashboard.monitor import MAX_BYTES, Monitor
from finshield.dashboard.views import VIEWS

LOG = logging.getLogger("finshield.dashboard")
st.set_page_config(page_title="FinShield AI · Counter monitor", layout="wide")
st.markdown("""<style>
header[data-testid="stHeader"], .stElementContainer:has(.stMarkdown) {display:none!important}
.stMainBlockContainer {padding:0!important; max-width:none!important}
.stVerticalBlock {gap:0}
.stApp {background:#f3f6f8}
</style>""", unsafe_allow_html=True)
dashboard = components.declare_component(
    "finshield", path=str(Path(__file__).parent / "finshield" / "dashboard" / "web")
)


@st.cache_resource
def demo() -> Examples:
    return Examples()


examples = demo()
if "monitor" not in st.session_state:
    st.session_state.monitor = Monitor(examples)
monitor = st.session_state.monitor
reply = st.session_state.get("reply", {})
packet = dashboard(reply=reply, catalog=examples.catalog(), views=VIEWS,
                   limit=MAX_BYTES, key="counter", default=None)
if isinstance(packet, dict) and packet.get("id") != reply.get("id"):
    try:
        response = monitor.handle(packet)
    except Exception as exc:
        # Do not include user-controlled inputs, local paths or OCR text in diagnostics.
        LOG.warning("Counter action failed (%s)", type(exc).__name__)
        monitor.clear()
        response = {"error": "Analysis stopped. Check the media format and try again."}
    st.session_state.reply = dict(response, id=packet.get("id"))
    st.rerun()

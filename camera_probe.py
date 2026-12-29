"""Milestone 1. A processed reply proves browser-to-Python frame delivery."""
import logging
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from finshield.probe import process_frame

LOG = logging.getLogger("finshield.probe")
st.set_page_config(page_title="FinShield AI | Camera feasibility")
st.title("FinShield AI · Camera feasibility")
st.write("Point the camera at an authorized, object-only test scene before starting. "
         "The grayscale view is returned by the Python process. Audio is disabled.")
camera = components.declare_component("local_camera", path=str(Path(__file__).parent / "finshield" / "camera"))
reply = st.session_state.get("reply", {})
packet = camera(reply=reply, key="camera", default=None)
if isinstance(packet, dict) and packet.get("id") != reply.get("id"):
    packet_id = packet.get("id")
    response = {"id": packet_id}
    if packet.get("kind") == "frame":
        try:
            response["preview"] = process_frame(packet.get("jpeg", ""))
        except ValueError:
            LOG.warning("Rejected malformed camera frame")
            response["error"] = "Frame rejected. Stop and restart the probe."
    st.session_state.reply = response
    st.rerun()

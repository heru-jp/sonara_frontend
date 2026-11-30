"""Sonara entry point. Run from the repository root with Streamlit."""
import os
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("SONARA_MODEL", ROOT / "models/sonara_dprnn_best.pth")).expanduser()
if not MODEL_PATH.is_absolute():
    MODEL_PATH = ROOT / MODEL_PATH

st.set_page_config(page_title="Sonara | Studio", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(ROOT / 'assets/style.css').read_text()}</style>", unsafe_allow_html=True)

from views.audio_studio import render as audio_studio
from views.transcript import render as transcript
from views.about import render as about
from studio import duration_label, clear_session

if "page" not in st.session_state:
    st.session_state.page = "Audio Studio"

with st.sidebar:
    st.markdown('''<div class="sonara-brand"><svg width="30" height="32" viewBox="0 0 30 32" aria-hidden="true"><rect x="0" y="11" width="4" height="10" rx="2" fill="#818CF8"/><rect x="6" y="6" width="4" height="20" rx="2" fill="#818CF8"/><rect x="12" y="2" width="4" height="28" rx="2" fill="#818CF8"/><rect x="18" y="7" width="4" height="18" rx="2" fill="#2DD4BF"/><rect x="24" y="11" width="4" height="10" rx="2" fill="#2DD4BF"/></svg>sonara</div>''', unsafe_allow_html=True)
    st.divider()
    page = st.radio("Navigation", ["Audio Studio", "Transcript", "About"], key="page", label_visibility="collapsed")
    st.divider()
    recording = st.session_state.get("recording")
    if recording:
        st.caption("CURRENT SESSION")
        st.text(recording["name"])
        st.caption(duration_label(recording["duration"]) + (" · 2 speakers" if st.session_state.get("result") else " · Original"))
        st.button("Clear session", on_click=clear_session, use_container_width=True)
    st.caption("Model file found" if MODEL_PATH.is_file() else "Model unavailable")
    st.caption("Le Wagon · Tokyo")

if page == "Audio Studio":
    audio_studio(MODEL_PATH)
elif page == "Transcript":
    transcript()
else:
    about()

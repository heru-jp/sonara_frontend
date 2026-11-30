import streamlit as st
from studio import heading

def render():
    heading("About Sonara", "Speech separation and transcription for two-speaker recordings.")
    st.subheader("Speech separation")
    st.write("DPRNN-TasNet · PyTorch · Asteroid")
    st.write("Audio is downmixed to mono at 8 kHz, separated in overlapping chunks and reassembled into two tracks.")
    st.subheader("Transcription")
    st.write("Faster-Whisper · Local inference")
    st.write("Each separated track is transcribed individually. Timestamped segments are sorted into a combined conversation.")
    st.divider()
    st.write("Le Wagon Tokyo · Data Science & AI")
    st.caption("Use recordings only with appropriate consent. Model outputs and speaker labels are estimates.")

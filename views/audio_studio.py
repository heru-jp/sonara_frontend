"""Audio input, separation, playback and complete recording downloads."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from api_client import predict_url, run_remote_separation
from audio_engine import audio_duration, envelope, audio_mime
from studio import (COLORS, NAMES, SLUGS, heading, duration_label, prepare_recording,
                    audio_export, audio_archive)


def plot_track(waveform, index, peak, duration):
    t, low, high = waveform
    fig = go.Figure(go.Scatter(x=np.repeat(t, 3), y=np.column_stack([low, high, np.full(len(t), np.nan)]).ravel(),
                              mode="lines", line=dict(color=COLORS[index], width=1.1), hoverinfo="skip"))
    fig.update_layout(height=112, margin=dict(l=5, r=5, t=4, b=23),
                      paper_bgcolor="#1A1E2B", plot_bgcolor="#1A1E2B", font=dict(color="#94A3B8", size=10))
    fig.update_xaxes(range=[0,duration], ticksuffix="s", showgrid=False)
    fig.update_yaxes(range=[-peak,peak], showticklabels=False, showgrid=False, zerolinecolor="#33394B")
    return fig


def show_tracks(recording, result):
    paths = [recording["source"]] + (result["paths"] if result else [])
    st.subheader("Audio tracks")
    st.caption(f"{duration_label(recording['duration'])} · {len(paths)} track(s)")
    owner = result if result else recording
    if "figures" not in owner:
        waves = [envelope(path) for path in paths]
        peak = max(.001, max(float(np.max(np.abs(np.concatenate((low, high))))) for _, low, high in waves)) * 1.05
        owner["figures"] = [plot_track(wave, i, peak, audio_duration(paths[i])) for i, wave in enumerate(waves)]
    for i, path in enumerate(paths):
        with st.container(border=True):
            st.markdown(f'<div class="sonara-track"><span class="sonara-dot" style="background:{COLORS[i]}"></span>{NAMES[i]}</div>', unsafe_allow_html=True)
            st.plotly_chart(owner["figures"][i], use_container_width=True, config={"displaylogo":False, "displayModeBar":False}, key=f"wave_{i}")
            st.caption(f"Duration: {duration_label(audio_duration(path))}")
            # Pass the entire native file to the player. No 60-second slicing.
            st.audio(str(path), format=audio_mime(path))
    st.caption("Full-length playback and downloads use the original sample rates. Separated audio is returned by the cloud API.")
    if result and result["uncertain"]:
        st.warning(f"Speaker matching was uncertain at {result['uncertain']} chunk boundaries. Voices may switch tracks.")


def show_exports(recording, result):
    st.subheader("Export audio")
    index = st.radio("Track", list(range(3 if result else 1)), format_func=lambda i:NAMES[i], horizontal=True)
    fmt = st.radio("File format", ["FLAC","WAV"], horizontal=True)
    try:
        with st.spinner("Preparing download…"):
            path = audio_export(recording, result, index, fmt)
        mime = "audio/flac" if fmt=="FLAC" else "audio/wav"
        with path.open("rb") as file:
            st.download_button(f"Download {NAMES[index]} ({fmt})", file, file_name=f"{PathName(recording)}_{SLUGS[index]}.{fmt.lower()}", mime=mime, on_click="ignore", use_container_width=True)
        if result:
            # Prepare ZIP only when asked, to avoid duplicating large files unnecessarily.
            if st.button("Prepare all tracks (.zip)", use_container_width=True):
                with st.spinner("Preparing archive…"):
                    audio_archive(recording, result, fmt)
            if fmt in result["archives"]:
                with result["archives"][fmt].open("rb") as file:
                    st.download_button("Download all tracks (.zip)", file, file_name=f"{PathName(recording)}_audio.zip", mime="application/zip", on_click="ignore", use_container_width=True)
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(f"Could not prepare export: {exc}")


def PathName(recording):
    from pathlib import Path
    return Path(recording["name"]).stem


def render():
    heading("Audio studio", "Upload or record a conversation to separate its speakers.")
    revision = st.session_state.get("input_revision", 0)
    with st.container(border=True):
        source = st.radio("Audio source", ["📁 Upload file", "🎙️ Record audio"], horizontal=True, label_visibility="collapsed", key="source_mode")
        if source.startswith("📁"):
            uploaded = st.file_uploader("Drop your audio here", type=["flac","wav","ogg"], key=f"upload_{revision}")
        else:
            uploaded = st.audio_input("Record a conversation", sample_rate=16000, key=f"record_{revision}")
            st.caption("Record with everyone's consent. Separation starts after you stop recording.")
        # Widget state may disappear when navigating away. Keep the prepared file independently.
        if uploaded is not None:
            try:
                with st.spinner("Preparing audio…"):
                    prepare_recording(uploaded)
            except Exception as exc:
                st.error(f"Could not read this recording: {exc}")
                return
        recording = st.session_state.get("recording")
        if recording:
            st.caption(f"Selected: {recording['name']} · {duration_label(recording['duration'])}")
        if not predict_url():
            st.warning("Set SONARA_API_URL to your deployed /predict endpoint.")
        run = st.button("Separate speakers", type="primary", disabled=not recording or not predict_url(), use_container_width=True)
    if not recording:
        return
    if run:
        st.session_state.pop("result", None)
        st.session_state.pop("transcript_result", None)
        progress = st.progress(0.0, text="Preparing cloud separation…")
        try:
            st.session_state.result = run_remote_separation(recording, progress)
        except Exception as exc:
            st.error(f"Separation failed: {exc}")
        finally:
            progress.empty()
    result = st.session_state.get("result")
    show_tracks(recording, result)
    show_exports(recording, result)
    if result:
        st.button("Continue to transcript →", on_click=lambda: st.session_state.update(page="Transcript"), use_container_width=True)

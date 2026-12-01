"""Shared state and full-length session/export utilities."""
import hashlib
import tempfile
import zipfile
from pathlib import Path
import streamlit as st
from audio_engine import audio_duration, convert_audio

COLORS = ("#94A3B8", "#818CF8", "#2DD4BF")
NAMES = ("Full conversation", "Speaker 01", "Speaker 02")
SLUGS = ("conversation", "speaker_1", "speaker_2")


def duration_label(seconds):
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


def heading(title, subtitle, color=COLORS[1]):
    st.markdown(f'<div class="sonara-heading">{title}<span style="color:{color}">.</span></div><div class="sonara-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def clear_session():
    for key in ("transcript_result", "result", "recording"):
        st.session_state.pop(key, None)
    # A new widget key resets old upload/record widgets without mutating them.
    st.session_state["input_revision"] = st.session_state.get("input_revision", 0) + 1


def input_key(uploaded):
    ident = getattr(uploaded, "file_id", None)
    if ident is None:
        ident = hashlib.sha256(uploaded.getbuffer()).hexdigest()
    return (uploaded.name, uploaded.size, ident)


def prepare_recording(uploaded):
    key = input_key(uploaded)
    old = st.session_state.get("recording")
    if old and old["key"] == key:
        return old
    temporary = tempfile.TemporaryDirectory(prefix="sonara_input_")
    folder = Path(temporary.name)
    try:
        # Retain the actual upload for lossless-format original exports.
        source = folder / ("input" + Path(uploaded.name).suffix.lower())
        with source.open("wb") as file:
            file.write(uploaded.getbuffer())
        duration = audio_duration(source)
        recording = dict(key=key, name=Path(uploaded.name).name, temp=temporary,
                         source=source, duration=duration, exports={})
    except Exception:
        temporary.cleanup()
        raise
    st.session_state.pop("result", None)
    st.session_state.pop("transcript_result", None)
    st.session_state["recording"] = recording
    return recording


def audio_export(recording, result, index, fmt):
    """Download the original file or convert it to the requested format."""
    owner = recording if index == 0 else result
    if owner is None:
        raise ValueError("Separate speakers first.")
    key = (index, fmt)
    if key in owner["exports"]:
        return owner["exports"][key]
    source = recording["source"] if index == 0 else result["paths"][index - 1]
    if source.suffix.lower() == f".{fmt.lower()}":
        path = source
    else:
        path = Path(owner["temp"].name) / f"{SLUGS[index]}.{fmt.lower()}"
        convert_audio(source, path, fmt)
    owner["exports"][key] = path
    return path


def audio_archive(recording, result, fmt):
    if fmt not in result["archives"]:
        path = Path(result["temp"].name) / f"all_tracks_{fmt.lower()}.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            for index in range(3):
                item = audio_export(recording, result, index, fmt)
                archive.write(item, arcname=f"{SLUGS[index]}.{fmt.lower()}")
        result["archives"][fmt] = path
    return result["archives"][fmt]

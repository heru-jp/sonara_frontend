"""Shared state and full-length inference/export utilities."""
import hashlib
import logging
import os
import tempfile
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
import streamlit as st
from audio_engine import SAMPLE_RATE, read_audio, load_model, separate, shared_gain, export_flac, BLOCK_SECONDS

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
        audio, duration, rate = read_audio(source, folder / "mixture.npy")
        recording = dict(key=key, name=Path(uploaded.name).name, temp=temporary,
                         source=source, audio=audio, duration=duration, rate=rate, exports={})
    except Exception:
        temporary.cleanup()
        raise
    st.session_state.pop("result", None)
    st.session_state.pop("transcript_result", None)
    st.session_state["recording"] = recording
    return recording


def preferred_device():
    import torch
    if os.getenv("SONARA_DEVICE"):
        return os.environ["SONARA_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@st.cache_resource(show_spinner=False)
def cached_model(path, modified, device):
    return load_model(path, device)


def run_separation(recording, model_path, progress):
    temporary = tempfile.TemporaryDirectory(prefix="sonara_output_")
    folder = Path(temporary.name)
    device = preferred_device()
    def update(done, total, seconds):
        progress.progress(done / total, text=f"Separating · {duration_label(seconds)} / {duration_label(recording['duration'])}")
    def predict(target):
        model, lock = cached_model(str(model_path), model_path.stat().st_mtime_ns, target)
        return separate(recording["audio"], model, lock, target, output_path=folder / "speakers.npy", progress=update)
    try:
        try:
            tracks, uncertain = predict(device)
        except (RuntimeError, NotImplementedError) as exc:
            if device == "cpu" or os.getenv("SONARA_DEVICE"):
                raise
            logging.warning("Accelerator failed; retry on CPU: %s", exc)
            progress.progress(0.0, text="Retrying on CPU…")
            tracks, uncertain = predict("cpu")
        gain = shared_gain(recording["audio"], *tracks)
        paths = []
        for i, track in enumerate(tracks, 1):
            path = folder / f"speaker_{i}.flac"
            export_flac(track, path, gain)
            paths.append(path)
        return dict(temp=temporary, tracks=tracks, paths=paths, gain=gain, uncertain=uncertain,
                    exports={(1,"FLAC"):paths[0], (2,"FLAC"):paths[1]}, archives={})
    except Exception:
        temporary.cleanup()
        raise


def audio_export(recording, result, index, fmt):
    """Original retains source channels/rate; separated tracks retain 8 kHz mono."""
    owner = recording if index == 0 else result
    if owner is None:
        raise ValueError("Separate speakers first.")
    key = (index, fmt)
    if key in owner["exports"]:
        return owner["exports"][key]
    path = Path(owner["temp"].name) / f"{SLUGS[index]}.{fmt.lower()}"
    # FLAC is limited to eight channels. Typical mono/stereo files work unchanged.
    subtype = "PCM_24"
    if index == 0:
        with sf.SoundFile(recording["source"]) as source:
            if fmt == "WAV" and source.subtype in ("FLOAT", "DOUBLE", "PCM_32"):
                subtype = source.subtype
            with sf.SoundFile(path, mode="w", samplerate=source.samplerate,
                              channels=source.channels, format=fmt, subtype=subtype) as out:
                for block in source.blocks(blocksize=source.samplerate * BLOCK_SECONDS, dtype="float64", always_2d=True):
                    out.write(block)
    else:
        # Export the same amplitude-scaled signal in both formats.
        with sf.SoundFile(path, mode="w", samplerate=SAMPLE_RATE, channels=1, format=fmt, subtype=subtype) as out:
            track = result["tracks"][index-1]
            step = SAMPLE_RATE * BLOCK_SECONDS
            for start in range(0, len(track), step):
                out.write(track[start:start+step] * result["gain"])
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

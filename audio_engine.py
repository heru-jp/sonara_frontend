"""Audio display and optional format conversion. No model preprocessing."""
from pathlib import Path

import numpy as np
import soundfile as sf


def audio_duration(path):
    info = sf.info(path)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError("The audio file is empty.")
    return info.duration


def envelope(path, bins=1600):
    """Read one waveform bin at a time, preserving the native sample rate."""
    with sf.SoundFile(path) as audio:
        edges = np.linspace(0, len(audio), min(bins, len(audio)) + 1, dtype=int)
        low, high = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            block = audio.read(int(b - a), dtype="float32", always_2d=True)
            low.append(block.min())
            high.append(block.max())
        times = (edges[:-1] + edges[1:]) / (2 * audio.samplerate)
    return times, np.array(low), np.array(high)


def audio_mime(path):
    """Native browser audio type; playback uses the entire file."""
    return {".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg"}[
        Path(path).suffix.lower()
    ]


def convert_audio(source, destination, fmt):
    """Convert only when the user selects a different download format."""
    with sf.SoundFile(source) as audio:
        subtype = "PCM_24"
        if fmt == "WAV" and audio.subtype in ("FLOAT", "DOUBLE", "PCM_32"):
            subtype = audio.subtype
        with sf.SoundFile(destination, "w", samplerate=audio.samplerate,
                          channels=audio.channels, format=fmt, subtype=subtype) as out:
            for block in audio.blocks(blocksize=audio.samplerate * 30,
                                      dtype="float64", always_2d=True):
                out.write(block)
    return Path(destination)

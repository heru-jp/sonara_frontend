"""Sonara inference: full recordings, bounded model input, overlap matching."""
from io import BytesIO
from math import gcd, ceil
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 8000
CHUNK_SECONDS = 30
OVERLAP_SECONDS = 5
BLOCK_SECONDS = 30


def allocate(shape, path=None):
    if path is None:
        return np.empty(shape, dtype=np.float32)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def read_audio(data, output_path=None):
    """Read every frame, downmix and resample in bounded blocks to RAM or disk."""
    source_input = BytesIO(data) if isinstance(data, bytes) else data
    if hasattr(source_input, "seek"):
        source_input.seek(0)
    with sf.SoundFile(source_input) as source:
        sr, frames = source.samplerate, len(source)
        duration = frames / sr
        if duration < 0.5:
            raise ValueError("Please upload at least half a second of audio.")
        n = (frames * SAMPLE_RATE + sr - 1) // sr
        audio = allocate((n,), output_path)
        factor = gcd(sr, SAMPLE_RATE)
        up, down = SAMPLE_RATE // factor, sr // factor
        # Whole-second block boundaries lie on both sample grids. Context
        # keeps the resampling filter from creating artifacts at block edges.
        for start in range(0, frames, sr * BLOCK_SECONDS):
            end = min(frames, start + sr * BLOCK_SECONDS)
            left = max(0, start - sr)
            right = min(frames, end + sr)
            source.seek(left)
            block = source.read(right - left, dtype="float32", always_2d=True)
            if len(block) != right - left or not np.isfinite(block).all():
                raise ValueError("The recording contains missing or invalid samples.")
            mono = block.mean(axis=1)
            converted = resample_poly(mono, up, down) if sr != SAMPLE_RATE else mono
            a = start * SAMPLE_RATE // sr
            b = (end * SAMPLE_RATE + sr - 1) // sr
            offset = (start - left) * SAMPLE_RATE // sr
            audio[a:b] = converted[offset:offset + b - a]
    if isinstance(audio, np.memmap):
        audio.flush()
    return audio, duration, sr


def load_model(checkpoint: str, device_name: str):
    """Load the trusted local state_dict, using the training architecture."""
    import torch
    from asteroid.models import DPRNNTasNet

    model = DPRNNTasNet(
        n_src=2, n_filters=64, kernel_size=16, stride=8,
        bn_chan=64, hid_size=64, chunk_size=100, hop_size=50,
        n_repeats=3, rnn_type="LSTM", bidirectional=True,
        sample_rate=SAMPLE_RATE,
    )
    weights = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    weights = {k.removeprefix("module."): v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    return model.to(device_name).eval(), Lock()


def predict_chunk(audio, model, lock, device_name):
    import torch

    x = torch.from_numpy(np.ascontiguousarray(audio)).reshape(1, 1, -1).to(device_name)
    with lock, torch.inference_mode():
        result = model(x)[0].cpu().numpy()
    if result.shape != (2, len(audio)) or not np.isfinite(result).all():
        raise ValueError(f"Unexpected model output: {result.shape}.")
    return result


def match_speakers(previous, current):
    """Compare both output permutations in the common audio interval."""
    a = previous.astype(np.float64)
    b = current.astype(np.float64)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    denominator = a_norm[:, None] * b_norm[None, :]
    valid = (a_norm[:, None] > 1e-5 * np.sqrt(a.shape[1])) & (b_norm[None, :] > 1e-5 * np.sqrt(b.shape[1]))
    scores = np.divide(np.abs(a @ b.T), denominator,
                       out=np.zeros((2, 2)), where=valid)
    same = scores[0, 0] + scores[1, 1]
    swapped = scores[0, 1] + scores[1, 0]
    uncertain = max(same, swapped) < 0.3 or abs(same - swapped) < 0.1
    return swapped > same, uncertain


def separate(audio, model, lock, device_name, output_path=None,
             chunk_seconds=CHUNK_SECONDS, overlap_seconds=OVERLAP_SECONDS,
             progress=None):
    """Separate a full recording with permutation matching and crossfades."""
    chunk = int(chunk_seconds * SAMPLE_RATE)
    overlap = int(overlap_seconds * SAMPLE_RATE)
    if not 0 < overlap < chunk / 2:
        raise ValueError("Overlap must be positive and shorter than half a chunk.")
    hop = chunk - overlap
    n = len(audio)
    output = allocate((2, n), output_path)
    total = 1 + max(0, ceil((n - chunk) / hop))
    written = 0
    uncertain_count = 0
    for i in range(total):
        start = i * hop
        end = min(start + chunk, n)
        prediction = predict_chunk(audio[start:end], model, lock, device_name)
        common = max(0, written - start)
        if common:
            swap, uncertain = match_speakers(output[:, start:written], prediction[:, :common])
            uncertain_count += int(uncertain)
            if swap:
                prediction = prediction[::-1]
            fade = np.linspace(0, 1, common, dtype=np.float32)
            output[:, start:written] = (output[:, start:written] * (1 - fade)
                                         + prediction[:, :common] * fade)
        output[:, start + common:end] = prediction[:, common:]
        written = end
        if progress is not None:
            progress(i + 1, total, end / SAMPLE_RATE)
    if isinstance(output, np.memmap):
        output.flush()
    return output, uncertain_count


def track_peak(track):
    """Find the peak without allocating an entire long recording."""
    step = SAMPLE_RATE * BLOCK_SECONDS
    return max((float(np.max(np.abs(track[i:i+step])))
                for i in range(0, len(track), step)), default=0.0)


def shared_gain(*tracks):
    peak = max(track_peak(track) for track in tracks)
    return min(1.0, 0.999 / max(peak, 1e-8))


def encode_audio(audio, gain=1.0, fmt="WAV"):
    """Encode a short preview for browser playback."""
    buffer = BytesIO()
    sf.write(buffer, audio * gain, SAMPLE_RATE, format=fmt,
             subtype="PCM_24" if fmt == "FLAC" else "PCM_16")
    return buffer.getvalue()


def export_flac(audio, path, gain=1.0):
    """Write the entire track in bounded blocks, not one huge byte buffer."""
    with sf.SoundFile(path, mode="w", samplerate=SAMPLE_RATE, channels=1,
                      format="FLAC", subtype="PCM_24") as file:
        step = SAMPLE_RATE * BLOCK_SECONDS
        for start in range(0, len(audio), step):
            file.write(audio[start:start+step] * gain)


def envelope(audio, bins=1800):
    boundaries = np.linspace(0, len(audio), min(bins, len(audio)) + 1, dtype=int)
    low, high = [], []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        low.append(np.min(audio[a:b]))
        high.append(np.max(audio[a:b]))
    t = (boundaries[:-1] + boundaries[1:]) / (2 * SAMPLE_RATE)
    return t, np.asarray(low), np.asarray(high)

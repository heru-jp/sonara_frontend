# Sonara — Midnight Studio

Streamlit workspace for two-speaker separation and optional local transcription.

## Add to the existing Sonara repository

Copy app.py, studio.py, audio_engine.py, transcription_engine.py, views/, assets/ and .streamlit/config.toml into the repository root. Keep your existing pyproject.toml and uv.lock. Do not replace your model folder or existing Git configuration.

```bash
uv add 'streamlit>=1.42,<2' plotly 'faster-whisper>=1.1,<2'
```

The existing inference dependencies are torch, asteroid, numpy, scipy and soundfile. Install any missing ones via `uv add`. For a standalone environment, Python 3.11 is a reasonable starting point: `uv venv --python 3.11`, then `uv pip install -r requirements.txt`, then `uv run --no-project streamlit run app.py`.

Place your trusted trained state_dict at `models/sonara_dprnn_best.pth`, or specify a different name:

```bash
SONARA_MODEL=models/dprnn_v2.pth uv run streamlit run app.py
```

The checkpoint must match the previous DPRNN-TasNet architecture. No weights are included. If your model is already in the default path, use `uv run streamlit run app.py`.

## Workflow

Audio Studio: upload FLAC/WAV/OGG or record with the browser microphone, separate speakers, listen to all three tracks, export FLAC/WAV individually or ZIP all three. The original export preserves source sample rate and channels (PCM conversion may change bit depth); separated outputs are mono 8 kHz. Previews are limited to a selectable 60-second window to keep the browser responsive; processing and downloads are full length.

Transcript: use existing separated tracks, select language (or auto-detect) and click Transcribe. Faster-Whisper small multilingual model is the default. The first run downloads model weights. CPU int8 is used for portability; audio stays on the machine/server hosting Streamlit, not an external transcription API. Filter by speaker or combined conversation and download TXT/CSV/SRT or ZIP. SRT combined cues may overlap.

## Limits and troubleshooting

- Streamlit upload limit is 2 GB (configurable). Upload/download widgets hold file bytes in RAM; large or simultaneous exports can require substantial memory. Temporary files and memory-mapped arrays keep inference bounded, but sufficient disk space is required. For very large files use a file-storage/download backend instead of Streamlit widgets.
- DPRNN uses 30-second chunks and 5-second overlap, inherited from the previous release. Overlap matching is heuristic; speaker swaps can occur, especially during silence. Residual speech can lead to duplicate transcription.
- Device selection is automatic CUDA/MPS/CPU, with CPU retry for supported accelerator errors. Override with SONARA_DEVICE if needed.
- Recording is processed after stop, not live streaming. Microphone access requires browser permission and localhost or HTTPS.
- Navigation preserves the current session, but browser reload/disconnect or server restart can lose it. Clear session removes the current data from session state; temporary files are managed by Python TemporaryDirectory objects, not a permanent project store.
- Fonts load from Google Fonts if the browser allows it, with local fallback. Streamlit CSS selectors may change across versions.

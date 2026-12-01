# Sonara — Midnight Studio (Slim cloud frontend)

Original Midnight Studio styling, navigation, audio playback, waveforms and transcript workspace. Speaker separation runs exclusively in the deployed Cloud Run API. The frontend sends the original file and uses the two returned audio files without resampling, normalization or re-encoding. Only waveform display, full-length native-file playback and optional WAV/FLAC conversion are handled locally. Faster-Whisper remains on the Streamlit host (CPU int8), because no cloud transcription endpoint is configured.

## Start

Copy these files into the frontend repository, keeping `.git/` and backing up any local changes. Keep your existing `.env` if it contains credentials. The supplied `.env.example` documents the URL; `.env` is included with the public prediction URL only. Optional settings: `SONARA_API_TOKEN`, `SONARA_API_TIMEOUT`.

```bash
uv sync
uv run streamlit run app.py
```

The first transcription downloads the selected Whisper model. Transcript speaker labels and time stamps rely on separated audio preserving the original timeline. Language selection, speaker filtering and TXT/CSV/SRT/ZIP exports remain available.

## API contract

POST multipart `file` to `SONARA_API_URL`. Expected response: a ZIP containing two readable WAV or FLAC speaker tracks. A matching speaker filename pattern is preferred if extra audio files are present. No fixed sample rate or gain is imposed by the client. The optional `X-Sonara-Uncertain` header is displayed when present. Cloud Run size/time limits still apply. Both tracks must match the original duration (within 0.25 seconds for frame/codec rounding). Shortened tracks are rejected with actual durations; the frontend does not pad missing speech or perform model chunking. Full-length playback can use more browser/server memory than the old previews, especially with very long WAV recordings. The live API contract has not been verified by this package's local tests.

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

Tests use synthetic audio and simulated API/Whisper responses; no live model inference is required.

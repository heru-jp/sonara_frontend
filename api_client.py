"""Send the original audio to the cloud and keep the returned tracks unchanged."""
import os
import logging
import mimetypes
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx
from dotenv import load_dotenv
from audio_engine import audio_duration

load_dotenv(Path(__file__).resolve().parent / ".env")
DEFAULT_URL = "https://sonara-api-1008060047689.asia-northeast1.run.app/predict"


def predict_url():
    return os.getenv("SONARA_API_URL", DEFAULT_URL).strip()


def api_error(response, source):
    # Cloud Run sometimes returns an empty response body on HTTP 500.
    # Read only a small excerpt rather than buffering a large error response.
    body = bytearray()
    for block in response.iter_bytes(chunk_size=1024):
        body.extend(block)
        if len(body) >= 4096:
            break
    detail = bytes(body[:4096]).decode("utf-8", errors="replace").strip()
    if not detail:
        detail = "The backend returned no error details."
    trace = response.headers.get("X-Cloud-Trace-Context") or response.headers.get("X-Request-ID")
    message = (
        f"Sonara API HTTP {response.status_code}: {detail}\n\n"
        f"Upload: {source.suffix.lower()} · {source.stat().st_size / 1_000_000:.2f} MB."
    )
    if trace:
        message += f"\n\nRequest trace: {trace}"
    if response.status_code >= 500:
        message += ("\n\nThe request reached the backend, but processing failed. "
                    "Check the sonara-api Cloud Run logs for this request.")
    logging.getLogger(__name__).error("%s", message)
    return RuntimeError(message)


def run_remote_separation(recording, progress):
    temporary = tempfile.TemporaryDirectory(prefix="sonara_remote_")
    folder = Path(temporary.name)
    archive_path = folder / "speakers.zip"
    try:
        progress.progress(0.1, text="Sending audio to Sonara API…")
        headers = {}
        if os.getenv("SONARA_API_TOKEN"):
            headers["Authorization"] = "Bearer " + os.environ["SONARA_API_TOKEN"]
        timeout = float(os.getenv("SONARA_API_TIMEOUT", "600"))
        source_path = Path(recording["source"])
        mime = {".flac": "audio/flac", ".wav": "audio/wav", ".ogg": "audio/ogg"}.get(
            source_path.suffix.lower(), mimetypes.guess_type(recording["name"])[0] or "application/octet-stream"
        )
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=15)) as client:
            with source_path.open("rb") as source:
                with client.stream("POST", predict_url(), headers=headers,
                                   files={"file": (recording["name"], source, mime)}) as response:
                    if not response.is_success:
                        raise api_error(response, source_path)
                    uncertain = int(response.headers.get("X-Sonara-Uncertain", "0"))
                    progress.progress(0.8, text="Receiving separated tracks…")
                    with archive_path.open("wb") as destination:
                        for block in response.iter_bytes():
                            destination.write(block)

        paths = []
        durations = []
        input_duration = audio_duration(source_path)
        with zipfile.ZipFile(archive_path) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()
                       and not m.filename.startswith("__MACOSX/")
                       and not Path(m.filename).name.startswith(".")
                       and Path(m.filename).suffix.lower() in {".flac", ".wav"}]
            named = [m for m in members if re.search(r"(?:speaker|spk|source|track|output)[ _-]*\d+", Path(m.filename).stem, re.I)]
            if len(named) == 2:
                members = named
            if len(members) != 2:
                raise ValueError(f"Expected two separated audio files, found {len(members)}.")
            for i, member in enumerate(sorted(members, key=lambda m: m.filename.lower()), 1):
                path = folder / f"speaker_{i}{Path(member.filename).suffix.lower()}"
                # Use our own filenames rather than trusting paths from the ZIP.
                with archive.open(member) as source, path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                durations.append(audio_duration(path))
                paths.append(path)
        # The speakers must retain the input timeline for playback and transcription.
        # Allow a small codec/model frame-rounding difference, not missing speech.
        if any(abs(duration - input_duration) > 0.25 for duration in durations):
            details = ", ".join(f"Speaker {i}: {d:.2f}s" for i, d in enumerate(durations, 1))
            raise RuntimeError(
                f"Cloud API returned tracks with incorrect duration. Input: {input_duration:.2f}s; "
                f"{details}. The frontend sent the full file. "
                "Check backend chunking, padding/trimming and output assembly. "
                "Missing audio cannot be recovered by the frontend."
            )
        archive_path.unlink()
        progress.progress(1.0, text="Tracks ready")
        return dict(temp=temporary, paths=paths, durations=durations, uncertain=uncertain, exports={}, archives={})
    except Exception:
        temporary.cleanup()
        raise

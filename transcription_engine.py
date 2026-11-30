"""Transcribe the two separated files, preserving recording-relative timestamps."""
import csv
import io
import zipfile
from threading import Lock


def load_whisper(size="small"):
    from faster_whisper import WhisperModel
    # CPU int8 is portable, including Apple Silicon. No cloud transcription API.
    return WhisperModel(size, device="cpu", compute_type="int8"), Lock()


def transcribe_tracks(paths, model, lock, language=None, duration=0, progress=None):
    lines, languages = [], []
    for i, path in enumerate(paths, 1):
        if progress:
            progress((i-1)/2, f"Transcribing speaker {i}…")
        with lock:
            segments, info = model.transcribe(str(path), language=language, task="transcribe",
                                               vad_filter=True, beam_size=5, condition_on_previous_text=False)
            languages.append(info.language)
            for segment in segments:
                text = segment.text.strip()
                if text and segment.end > segment.start:
                    lines.append(dict(speaker=i, start=float(segment.start), end=float(segment.end), text=text))
                if progress and duration:
                    progress(min(i/2, ((i-1)+min(1,segment.end/duration))/2), f"Transcribing speaker {i}…")
        if progress:
            progress(i/2, f"Speaker {i} complete")
    return dict(lines=sorted(lines,key=lambda row:(row["start"], row["speaker"])), languages=languages)


def timestamp(seconds, milliseconds=False):
    ms = max(0, round(seconds*1000))
    sec, rem = divmod(ms,1000)
    h, sec = divmod(sec,3600)
    m,s = divmod(sec,60)
    base = f"{h:02}:{m:02}:{s:02}"
    return f"{base},{rem:03}" if milliseconds else base


def filter_lines(lines, speaker):
    return [line for line in lines if speaker==0 or line["speaker"]==speaker]


def export_transcript(lines, fmt):
    if fmt == "TXT":
        return "\n".join(f"[{timestamp(r['start'])}] Speaker {r['speaker']:02}: {r['text']}" for r in lines).encode("utf-8")
    if fmt == "CSV":
        out=io.StringIO(newline="")
        writer=csv.writer(out)
        writer.writerow(["speaker","start_seconds","end_seconds","text"])
        for r in lines:
            writer.writerow([r["speaker"],f"{r['start']:.3f}",f"{r['end']:.3f}",r["text"]])
        return out.getvalue().encode("utf-8-sig")
    if fmt == "SRT":
        return "\n\n".join(f"{i}\n{timestamp(r['start'],True)} --> {timestamp(r['end'],True)}\nSpeaker {r['speaker']:02}: {r['text']}" for i,r in enumerate(lines,1)).encode("utf-8") + b"\n"
    raise ValueError("Unsupported transcript format")


def transcript_archive(lines, fmt):
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for i, name in enumerate(["conversation","speaker_1","speaker_2"]):
            archive.writestr(f"{name}.{fmt.lower()}",export_transcript(filter_lines(lines,i),fmt))
    return out.getvalue()

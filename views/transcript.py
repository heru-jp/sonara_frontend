"""Dedicated transcript workspace. Uses separated audio in session state."""
from html import escape
import streamlit as st
from studio import heading, duration_label, COLORS
from transcription_engine import load_whisper, transcribe_tracks, timestamp, filter_lines, export_transcript, transcript_archive

LANGUAGES = {"Auto-detect":None,"English":"en","Japanese":"ja","German":"de","French":"fr","Spanish":"es","Chinese":"zh","Korean":"ko"}

@st.cache_resource(show_spinner=False)
def cached_whisper(size):
    return load_whisper(size)


def render():
    heading("Transcript", "Transcribe and export your conversation.", COLORS[2])
    recording = st.session_state.get("recording")
    result = st.session_state.get("result")
    if not recording or not result:
        st.info("Separate a recording in Audio Studio first.")
        st.button("Go to Audio Studio", on_click=lambda:st.session_state.update(page="Audio Studio"))
        return
    with st.container(border=True):
        st.text(recording["name"])
        a,b,c = st.columns(3)
        a.metric("Duration", duration_label(recording["duration"]))
        b.metric("Speakers", 2)
        current = st.session_state.get("transcript_result")
        c.metric("Language", " / ".join(dict.fromkeys(current["languages"])).upper() if current else "—")
        language = st.selectbox("Language", list(LANGUAGES))
        with st.expander("Transcription settings"):
            size = st.selectbox("Whisper model", ["tiny","base","small","medium"], index=2, help="Larger models need more memory and time.")
        run = st.button("Transcribe", type="primary", use_container_width=True)
    if run:
        progress = st.progress(0.0, text="Loading Whisper…")
        try:
            model, lock = cached_whisper(size)
            output = transcribe_tracks(result["paths"], model, lock, LANGUAGES[language], recording["duration"],
                                       lambda value,text:progress.progress(value,text=text))
            st.session_state.transcript_result = output
        except Exception as exc:
            st.error(f"Transcription failed: {exc}")
        finally:
            progress.empty()
    current = st.session_state.get("transcript_result")
    if not current:
        st.caption("The first transcription downloads the selected Whisper model. Audio is processed on the server running Sonara.")
        return
    lines=current["lines"]
    speaker=st.radio("View",[0,1,2],format_func=lambda i:["Conversation","Speaker 1","Speaker 2"][i],horizontal=True)
    selected=filter_lines(lines,speaker)
    st.caption(f"{len(selected)} segments · detected: {' / '.join(current['languages'])}")
    # Paginate transcripts so two-hour sessions don't create thousands of UI elements.
    page_size=50
    pages=max(1,(len(selected)+page_size-1)//page_size)
    page=st.number_input("Transcript page",min_value=1,max_value=pages,value=1,step=1,key=f"transcript_page_{speaker}") if pages>1 else 1
    if not selected:
        st.info("No speech detected in this selection.")
    else:
        with st.container(border=True):
            html=[]
            for row in selected[(page-1)*page_size:page*page_size]:
                color=COLORS[row["speaker"]]
                html.append(f'<div class="sonara-segment"><div class="sonara-segment-meta"><span style="color:{color}">Speaker {row["speaker"]:02}</span><span class="sonara-time">{timestamp(row["start"])}</span></div><div class="sonara-segment-text">{escape(row["text"])}</div></div>')
            st.markdown("".join(html),unsafe_allow_html=True)
    st.subheader("Export transcript")
    fmt=st.radio("Format",["TXT","CSV","SRT"],horizontal=True)
    label=["conversation","speaker_1","speaker_2"][speaker]
    mime={"TXT":"text/plain","CSV":"text/csv","SRT":"application/x-subrip"}[fmt]
    st.download_button(f"Download {label.replace('_',' ')} ({fmt})", export_transcript(selected,fmt),file_name=f"{label}.{fmt.lower()}",mime=mime,on_click="ignore",use_container_width=True)
    st.download_button("Download all transcripts (.zip)", transcript_archive(lines,fmt),file_name="sonara_transcripts.zip",mime="application/zip",on_click="ignore",use_container_width=True)
    with st.expander("Copy transcript"):
        st.code(export_transcript(selected,"TXT").decode("utf-8"),language=None)
    st.caption("Transcripts may contain mistakes or duplicated words from speaker leakage. Combined SRT cues can overlap when both people speak.")

"""Run with `uv run python -m unittest discover -s tests` from the project root."""
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
import audio_engine as ae
from transcription_engine import export_transcript, transcript_archive, transcribe_tracks, filter_lines
from threading import Lock
from types import SimpleNamespace


class CoreTests(unittest.TestCase):
    def test_long_audio_and_export(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sr = 16000
            t = np.arange(sr*65)/sr
            original = np.stack([.2*np.sin(2*np.pi*211*t), .1*np.sin(2*np.pi*317*t)],axis=1)
            sf.write(root/'input.wav',original,sr)
            self.assertEqual(ae.audio_duration(root/'input.wav'), 65)
            times, low, high = ae.envelope(root/'input.wav')
            self.assertEqual(len(times), 1600)
            self.assertTrue(np.all(low <= high))
            self.assertEqual(ae.audio_mime(root/'input.wav'), 'audio/wav')
            self.assertEqual(ae.audio_mime(root/'output.flac'), 'audio/flac')
            ae.convert_audio(root/'input.wav',root/'output.flac','FLAC')
            output = sf.info(root/'output.flac')
            self.assertEqual((output.frames, output.samplerate, output.channels), (65*sr, sr, 2))

    def test_transcript_merging_and_exports(self):
        class FakeWhisper:
            def transcribe(self,path,**kwargs):
                start=3 if path=='first' else 1
                return iter([SimpleNamespace(start=start,end=start+1,text=' hello, 世界 ')]),SimpleNamespace(language='en')
        result=transcribe_tracks(['first','second'],FakeWhisper(),Lock(),duration=5)
        rows=result['lines']
        self.assertEqual([r['speaker'] for r in rows],[2,1])
        self.assertEqual(len(filter_lines(rows,1)),1)
        self.assertIn('00:00:01,000 --> 00:00:02,000',export_transcript(rows,'SRT').decode())
        self.assertIn('世界',export_transcript(rows,'CSV').decode('utf-8-sig'))
        with zipfile.ZipFile(io.BytesIO(transcript_archive(rows,'TXT'))) as z:
            self.assertEqual(set(z.namelist()),{'conversation.txt','speaker_1.txt','speaker_2.txt'})
            self.assertNotIn('Speaker 02',z.read('speaker_1.txt').decode())

if __name__=='__main__':
    unittest.main()

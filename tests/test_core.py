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
    def test_long_audio_and_swapped_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sr = 16000
            t = np.arange(sr*65)/sr
            original = np.stack([.2*np.sin(2*np.pi*211*t), .1*np.sin(2*np.pi*317*t)],axis=1)
            sf.write(root/'input.wav',original,sr)
            audio, duration, rate = ae.read_audio(root/'input.wav',root/'input.npy')
            self.assertEqual((len(audio),duration,rate),(65*8000,65,16000))
            a = np.sin(2*np.pi*211*np.arange(len(audio))/8000).astype('float32')*.1
            b = np.sin(2*np.pi*317*np.arange(len(audio))/8000).astype('float32')*.1
            count = 0
            def fake(chunk,*args):
                nonlocal count
                start=count*25*8000
                out=np.stack([a[start:start+len(chunk)],b[start:start+len(chunk)]])
                count += 1
                return out if count%2 else out[::-1]
            with patch.object(ae,'predict_chunk',fake):
                tracks, uncertain=ae.separate(audio,None,None,'cpu',root/'tracks.npy')
            np.testing.assert_allclose(tracks,np.stack([a,b]),atol=1e-6)
            self.assertEqual(uncertain,0)
            ae.export_flac(tracks[0],root/'speaker.flac')
            self.assertEqual(sf.info(root/'speaker.flac').frames,65*8000)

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

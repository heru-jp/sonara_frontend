import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import httpx
import numpy as np
import soundfile as sf
from api_client import run_remote_separation


class Progress:
    def progress(self, value, text=None):
        pass


class ApiTests(unittest.TestCase):
    def test_remote_zip_preserves_amplitude_and_exports(self):
        audio = np.linspace(-.3, .3, 8000, dtype=np.float32)
        body = io.BytesIO()
        with zipfile.ZipFile(body, 'w') as archive:
            for i, track in enumerate((audio, -audio), 1):
                wav = io.BytesIO()
                sf.write(wav, track * .5, 8000, format='FLAC', subtype='PCM_24')
                archive.writestr(f'speaker_{i}.flac', wav.getvalue())
        def handler(request):
            self.assertEqual(request.method, 'POST')
            self.assertEqual(request.url.path, '/predict')
            body_sent = request.read()
            self.assertIn(b'name="file"', body_sent)
            self.assertIn(b'Content-Type: audio/wav', body_sent)
            return httpx.Response(200, content=body.getvalue(), headers={'X-Sonara-Gain':'.5','X-Sonara-Uncertain':'1'})
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'input.wav'
            sf.write(source, audio, 8000)
            recording = dict(source=source, name='input.wav')
            client = httpx.Client(transport=httpx.MockTransport(handler))
            with patch('api_client.httpx.Client', return_value=client):
                result = run_remote_separation(recording, Progress())
            try:
                with zipfile.ZipFile(io.BytesIO(body.getvalue())) as expected:
                    for i, path in enumerate(result['paths'], 1):
                        self.assertEqual(path.read_bytes(), expected.read(f'speaker_{i}.flac'))
                samples, rate = sf.read(result['paths'][0])
                np.testing.assert_allclose(samples, audio * .5, atol=1e-6)
                self.assertEqual(rate, 8000)
                self.assertNotIn('tracks', result)
                self.assertEqual(result['uncertain'], 1)
                self.assertTrue(all(p.is_file() for p in result['paths']))
                self.assertEqual(sf.info(result['paths'][0]).frames, 8000)
            finally:
                result['temp'].cleanup()

    def test_http_error(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'input.wav'
            sf.write(source, np.zeros(8000), 8000)
            client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(422, text='invalid file')))
            with patch('api_client.httpx.Client', return_value=client):
                with self.assertRaisesRegex(RuntimeError, 'HTTP 422'):
                    run_remote_separation(dict(source=source,name='input.wav'), Progress())

    def test_empty_http_500_has_diagnostic_message(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'input.wav'
            sf.write(source, np.zeros(8000), 8000)
            client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
                500, content=b'', headers={'X-Cloud-Trace-Context': 'trace-id/1;o=1'})))
            with patch('api_client.httpx.Client', return_value=client):
                with self.assertRaises(RuntimeError) as ctx:
                    run_remote_separation(dict(source=source, name='input.wav'), Progress())
            self.assertIn('HTTP 500', str(ctx.exception))
            self.assertIn('no error details', str(ctx.exception))
            self.assertIn('trace-id', str(ctx.exception))
            self.assertIn('Cloud Run logs', str(ctx.exception))

    def test_full_length_and_truncated_api_results(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "input.wav"
            rate = 8000
            sf.write(source, np.zeros(125 * rate), rate)
            recording = dict(source=source, name="input.wav")

            def response_for(seconds):
                body = io.BytesIO()
                with zipfile.ZipFile(body, "w") as archive:
                    for i, duration in enumerate(seconds, 1):
                        track = io.BytesIO()
                        sf.write(track, np.zeros(duration * rate), rate, format="FLAC")
                        archive.writestr(f"speaker_{i}.flac", track.getvalue())
                return httpx.Response(200, content=body.getvalue())

            def full_handler(request):
                self.assertIn(source.read_bytes(), request.read())
                return response_for((125, 125))

            client = httpx.Client(transport=httpx.MockTransport(full_handler))
            with patch("api_client.httpx.Client", return_value=client):
                result = run_remote_separation(recording, Progress())
            try:
                self.assertEqual(result["durations"], [125, 125])
                self.assertTrue(all(sf.info(p).frames == 125 * rate for p in result["paths"]))
            finally:
                result["temp"].cleanup()

            for seconds in ((60, 60), (125, 60)):
                with self.subTest(seconds=seconds):
                    client = httpx.Client(transport=httpx.MockTransport(lambda request: response_for(seconds)))
                    with patch("api_client.httpx.Client", return_value=client):
                        with self.assertRaisesRegex(RuntimeError, "Input: 125.00s; .*60.00s"):
                            run_remote_separation(recording, Progress())

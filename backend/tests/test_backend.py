"""Small end-to-end tests for the API, persistence and WAV export contract."""
from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from torch import nn

from app import main
from app.cloud_storage import LocalFileStorage
from app.job_store import JobStore
from app import pipeline

SOURCES = ("vocals", "drums", "bass", "other")


class TinySeparator(nn.Module):
    sources = SOURCES
    samplerate = 44100
    audio_channels = 2

    def forward(self, mixture):
        return torch.stack([mixture * scale for scale in (0.4, 0.3, 0.2, 0.1)], dim=1)


class MutableStorage:
    def __init__(self):
        self.jobs = {}

    def save_job_state(self, job_id, value):
        import copy
        self.jobs[job_id] = copy.deepcopy(value)

    def load_job_state(self, job_id):
        import copy
        return copy.deepcopy(self.jobs.get(job_id))


class JobStoreTests(unittest.TestCase):
    def test_reads_latest_state_from_shared_storage(self):
        storage = MutableStorage()
        first = JobStore(lambda: storage)
        second = JobStore(lambda: storage)
        first.create_job("job", "song.wav")
        self.assertEqual(second.get_job("job")["status"], "pending")
        first.update_job("job", status="done", progress=100)
        self.assertEqual(second.get_job("job")["status"], "done")


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.storage = LocalFileStorage(self.root / "storage")
        self.store = JobStore(lambda: self.storage)
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(main.settings, "WORK_DIR", self.root / "work"))
        self.stack.enter_context(patch.object(main, "get_model", return_value=TinySeparator()))
        self.stack.enter_context(patch.object(main, "get_model_metadata", return_value={"sha256": "test"}))
        self.stack.enter_context(patch.object(main, "MODEL_LOAD_ERROR", None))
        self.stack.enter_context(patch.object(main.settings, "STORAGE_BACKEND", "local"))
        self.stack.enter_context(patch.object(pipeline, "get_model", return_value=TinySeparator()))
        self.stack.enter_context(patch.object(main, "job_store", self.store))
        self.stack.enter_context(patch.object(pipeline, "job_store", self.store))
        self.stack.enter_context(patch.object(main, "get_storage", return_value=self.storage))
        self.stack.enter_context(patch.object(pipeline, "get_storage", return_value=self.storage))
        self.stack.enter_context(patch.object(self.store, "_storage_factory", lambda: self.storage))
        self.client = self.stack.enter_context(TestClient(main.app, base_url="http://testserver"))

    def tearDown(self):
        self.stack.close()
        self.temp.cleanup()

    @staticmethod
    def wav_bytes(frames=4410):
        data = np.full((frames, 2), 0.25, dtype=np.float32)
        stream = io.BytesIO()
        sf.write(stream, data, 44100, format="WAV", subtype="PCM_16")
        return stream.getvalue()

    def test_upload_separate_status_and_download_four_wavs(self):
        response = self.client.post("/separate", files={"file": ("song.wav", self.wav_bytes(), "audio/wav")})
        self.assertEqual(response.status_code, 200, response.text)
        job_id = response.json()["job_id"]
        job = self.client.get(f"/status/{job_id}").json()
        self.assertEqual(job["status"], "done")
        self.assertEqual(set(job["result_urls"]), {f"{name}.wav" for name in SOURCES})
        for name in SOURCES:
            url = job["result_urls"][f"{name}.wav"]
            downloaded = self.client.get(url)
            self.assertEqual(downloaded.status_code, 200)
            data, rate = sf.read(io.BytesIO(downloaded.content), dtype="float32", always_2d=True)
            self.assertEqual((rate, data.shape), (44100, (4410, 2)))
            self.assertTrue(np.isfinite(data).all())
        self.assertEqual(self.client.get("/health").json()["model"]["sha256"], "test")

    def test_health_and_upload_report_model_not_ready(self):
        with patch.object(main, "MODEL_LOAD_ERROR", "FileNotFoundError: model missing"):
            health = self.client.get("/health")
            upload = self.client.post("/separate", files={"file": ("song.wav", self.wav_bytes())})
        self.assertEqual(health.status_code, 503)
        self.assertFalse(health.json()["ready"])
        self.assertEqual(upload.status_code, 503)

    def test_rejects_empty_unsupported_and_oversized_uploads_without_leaks(self):
        self.assertEqual(self.client.post("/separate", files={"file": ("empty.wav", b"")}).status_code, 400)
        self.assertEqual(self.client.post("/separate", files={"file": ("document.txt", b"hello")}).status_code, 415)
        with patch.object(main.settings, "MAX_UPLOAD_BYTES", 8):
            response = self.client.post("/separate", files={"file": ("large.wav", b"x" * 9)})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(list(main.settings.WORK_DIR.iterdir()), [])

    def test_invalid_audio_becomes_failed_job_and_cleans_temp_files(self):
        with patch.object(pipeline, "decode_audio_file", side_effect=ValueError("bad audio")):
            response = self.client.post("/separate", files={"file": ("bad.wav", self.wav_bytes())})
        self.assertEqual(response.status_code, 200)
        job_id = response.json()["job_id"]
        job = self.client.get(f"/status/{job_id}").json()
        self.assertEqual(job["status"], "failed")
        self.assertIn("bad audio", job["error"])
        self.assertFalse((main.settings.WORK_DIR / job_id).exists())


class ExportTests(unittest.TestCase):
    def test_pcm16_export_uses_one_shared_gain_and_rejects_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as temp:
            values = torch.stack([torch.full((2, 64), x) for x in (2., .5, .25, .1)])
            gain = pipeline.export_pcm_stems(values, Path(temp), SOURCES)
            self.assertAlmostEqual(gain, (32767 / 32768) / 2)
            levels = []
            for source in SOURCES:
                audio, _ = sf.read(Path(temp) / f"{source}.wav", dtype="float32", always_2d=True)
                levels.append(float(np.max(np.abs(audio))))
            self.assertAlmostEqual(levels[0] / levels[1], 4.0, delta=5e-4)
            values[0, 0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                pipeline.export_pcm_stems(values, Path(temp), SOURCES)


if __name__ == "__main__":
    unittest.main()

"""Checkpoint contracts shared with the training/export pipeline."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from audio_sep.inference import load_checkpoint
from audio_sep.model import DEFAULT_SOURCES, DemucsLiteV2


class CheckpointCompatibilityTests(unittest.TestCase):
    def _round_trip(self, *, low_freq_cnn: bool, omit_branch_config: bool = False):
        torch.manual_seed(7)
        config = {
            "sources": list(DEFAULT_SOURCES),
            "channels": 4,
            "depth": 2,
            "low_freq_cnn": low_freq_cnn,
            "stft_n_fft": 64,
            "stft_hop": 16,
            "low_bins": 32,
            "lf_channels": 4,
            "lf_depth": 1,
        }
        model = DemucsLiteV2(**config).eval()
        mixture = torch.randn(1, 2, 129)
        with torch.inference_mode():
            expected = model(mixture)
        if omit_branch_config:
            config.pop("low_freq_cnn")

        checkpoint = {
            "format_version": 2,
            "model_kind": "lite",
            "model_config": config,
            "sources": list(DEFAULT_SOURCES),
            "sample_rate": 44100,
            "selected_weights": "raw",
            "model_state_dict": model.state_dict(),
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best_model.pth"
            torch.save(checkpoint, path)
            loaded, metadata = load_checkpoint(path)
        with torch.inference_mode():
            actual = loaded(mixture)
        self.assertEqual(metadata["sources"], list(DEFAULT_SOURCES))
        self.assertEqual(actual.shape, (1, 4, 2, 129))
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected)

    def test_hybrid_training_export_loads_in_backend(self):
        self._round_trip(low_freq_cnn=True)

    def test_older_waveform_export_without_branch_flag_loads(self):
        self._round_trip(low_freq_cnn=False, omit_branch_config=True)


if __name__ == "__main__":
    unittest.main()

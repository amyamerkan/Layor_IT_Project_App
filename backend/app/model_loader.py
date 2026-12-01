"""Load a pinned local or Hugging Face checkpoint and expose its identity."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import torch

from app.config import settings
from audio_sep.inference import load_checkpoint

_lock = threading.Lock()
_loaded_model: torch.nn.Module | None = None
_metadata: dict | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint() -> Path:
    if settings.CHECKPOINT_PATH:
        path = Path(settings.CHECKPOINT_PATH).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CHECKPOINT_PATH does not exist: {path}")
        return path
    if not settings.HF_MODEL_REPO:
        raise RuntimeError("Set CHECKPOINT_PATH or HF_MODEL_REPO/HF_MODEL_FILE")
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=settings.HF_MODEL_REPO,
        filename=settings.HF_MODEL_FILE,
        revision=settings.HF_MODEL_REVISION,
        token=settings.HF_TOKEN,
        cache_dir=str(settings.MODEL_CACHE_DIR),
    )
    return Path(path)


def get_model() -> torch.nn.Module:
    global _loaded_model, _metadata
    if _loaded_model is not None:
        return _loaded_model
    with _lock:
        if _loaded_model is not None:
            return _loaded_model
        path = resolve_checkpoint()
        checksum = sha256_file(path)
        if settings.EXPECTED_MODEL_SHA256 and checksum != settings.EXPECTED_MODEL_SHA256:
            raise ValueError("Checkpoint SHA256 does not match EXPECTED_MODEL_SHA256")
        model, checkpoint = load_checkpoint(path, device=settings.DEVICE)
        if tuple(model.sources) != settings.STEMS:
            raise ValueError(f"Checkpoint sources must be ordered as {settings.STEMS}; got {model.sources}")
        _metadata = {
            "path": path.name,
            "sha256": checksum,
            "model_kind": checkpoint["model_kind"],
            "model_config": checkpoint["model_config"],
            "epoch": checkpoint.get("epoch"),
            "selected_weights": checkpoint.get("selected_weights", "raw"),
            "selection_metric": checkpoint.get("monitor_key"),
            "selection_score_db": checkpoint.get("best_score_db"),
            "validation_snr_db": checkpoint.get("best_snr_db"),
            "sample_rate": checkpoint.get("sample_rate", settings.SAMPLE_RATE),
        }
        _loaded_model = model
        return model


def get_model_metadata() -> dict | None:
    return dict(_metadata) if _metadata else None


def reset_model_for_tests() -> None:
    global _loaded_model, _metadata
    with _lock:
        _loaded_model = None
        _metadata = None

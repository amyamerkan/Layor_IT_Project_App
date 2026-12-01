"""Validated environment settings shared by local and Modal deployments."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch

_USER_CACHE = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "layor" / "models"


def resolve_ffmpeg_binary() -> str:
    """Prefer an explicit/system FFmpeg, then the optional bundled executable."""
    explicit = os.getenv("FFMPEG_BINARY", "").strip()
    if explicit:
        return explicit
    system_binary = shutil.which("ffmpeg")
    if system_binary:
        return system_binary
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _positive_float(name: str, default: float) -> float:
    value = float(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


class Settings:
    PROJECT_NAME = "Layor Audio Separation API"
    VERSION = "3.0.0"
    STEMS = ("vocals", "drums", "bass", "other")
    SAMPLE_RATE = _positive_int("SAMPLE_RATE", 44100)
    SEGMENT_SECONDS = _positive_float("SEGMENT_SECONDS", 6.0)
    OVERLAP = float(os.getenv("OVERLAP_RATIO", "0.5"))
    if not 0 <= OVERLAP < 1:
        raise ValueError("OVERLAP_RATIO must be in [0, 1)")
    MAX_UPLOAD_BYTES = _positive_int("MAX_UPLOAD_MB", 50) * 1024 * 1024
    MAX_AUDIO_SECONDS = _positive_float("MAX_AUDIO_SECONDS", 600.0)
    FFMPEG_TIMEOUT_SECONDS = _positive_int("FFMPEG_TIMEOUT_SECONDS", 120)
    FFMPEG_BINARY = resolve_ffmpeg_binary()
    DEVICE_REQUESTED = os.getenv("MODEL_DEVICE", "auto").lower()
    if DEVICE_REQUESTED not in {"auto", "cpu", "cuda"}:
        raise ValueError("MODEL_DEVICE must be auto, cpu or cuda")
    if DEVICE_REQUESTED == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("MODEL_DEVICE=cuda was requested but CUDA is unavailable")
    DEVICE = "cuda" if DEVICE_REQUESTED == "cuda" or (
        DEVICE_REQUESTED == "auto" and torch.cuda.is_available()
    ) else "cpu"

    STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local").lower()
    if STORAGE_BACKEND not in {"azure", "local"}:
        raise ValueError("STORAGE_BACKEND must be azure or local")
    AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
    AZURE_CONTAINER_NAME = os.getenv("AZURE_CONTAINER_NAME", "audio-files")
    AZURE_SAS_EXPIRY_HOURS = _positive_int("AZURE_SAS_EXPIRY_HOURS", 24)
    PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
    STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "./storage")).expanduser().resolve()
    WORK_DIR = Path(os.getenv("WORK_DIR", "/tmp/layor_jobs")).expanduser().resolve()

    CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "")
    HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "")
    HF_MODEL_FILE = os.getenv("HF_MODEL_FILE", "best_model.pth")
    HF_MODEL_REVISION = os.getenv("HF_MODEL_REVISION", "main")
    HF_TOKEN = os.getenv("HF_TOKEN") or None
    MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", str(_USER_CACHE))).expanduser().resolve()
    EXPECTED_MODEL_SHA256 = os.getenv("EXPECTED_MODEL_SHA256", "").lower()


settings = Settings()
settings.WORK_DIR.mkdir(parents=True, exist_ok=True)
settings.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
if settings.STORAGE_BACKEND == "local":
    settings.STORAGE_DIR.mkdir(parents=True, exist_ok=True)

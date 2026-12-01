"""Validated decode, serialized inference and PCM16 export pipeline."""
from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from app.cloud_storage import get_storage
from app.config import settings
from app.job_store import job_store
from app.model_loader import get_model
from audio_sep.inference import load_audio, overlap_add

_inference_lock = threading.Lock()
_CONTENT_TYPES = {".mp3": "audio/mpeg", ".wav": "audio/wav",
                  ".flac": "audio/flac", ".m4a": "audio/mp4"}


def decode_audio_file(src_path: Path, job_dir: Path, sample_rate: int) -> tuple[torch.Tensor, Path]:
    """Decode supported user audio to finite stereo float WAV under a hard duration cap."""
    src_path, job_dir = Path(src_path), Path(job_dir)
    output = job_dir / "decoded.wav"
    command = [settings.FFMPEG_BINARY, "-nostdin", "-v", "error", "-y", "-i", str(src_path),
               "-t", str(settings.MAX_AUDIO_SECONDS + 0.25), "-ac", "2", "-ar", str(sample_rate),
               "-c:a", "pcm_f32le", str(output)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=settings.FFMPEG_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Giải mã âm thanh quá thời gian cho phép.") from exc
    if result.returncode:
        detail = (result.stderr or "").strip()[-300:]
        raise ValueError(f"Không giải mã được tệp âm thanh{': ' + detail if detail else '.'}")
    if not output.is_file() or output.stat().st_size == 0:
        raise ValueError("Tệp không chứa âm thanh hợp lệ.")
    info = sf.info(output)
    if info.channels != 2 or info.samplerate != sample_rate or info.frames <= 0:
        raise ValueError("Âm thanh giải mã không đúng định dạng stereo yêu cầu.")
    if info.frames > round(settings.MAX_AUDIO_SECONDS * sample_rate):
        raise ValueError(f"Thời lượng vượt quá {settings.MAX_AUDIO_SECONDS:g} giây.")
    mixture = load_audio(output, sample_rate=sample_rate)
    if not torch.isfinite(mixture).all():
        raise ValueError("Âm thanh đầu vào có giá trị không hợp lệ.")
    return mixture, output


def export_pcm_stems(estimates: torch.Tensor, output_dir: Path, sources,
                     sample_rate: int = 44100) -> float:
    """Write PCM16 stems with a single shared peak gain to preserve stem balance."""
    if estimates.ndim != 3 or estimates.shape[0] != len(sources) or estimates.shape[1] != 2:
        raise ValueError("Expected estimates shaped [4, stereo, samples].")
    if not torch.isfinite(estimates).all():
        raise ValueError("Model estimates contain NaN or infinity.")
    peak = float(estimates.abs().max()) if estimates.numel() else 0.0
    gain = min(1.0, (32767.0 / 32768.0) / peak) if peak > 0 else 1.0
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(sources):
        samples = (estimates[index].detach().float().cpu().numpy().T * gain)
        sf.write(output_dir / f"{name}.wav", samples, sample_rate, subtype="PCM_16")
    return gain


def process_separation_job(job_id: str, local_input_path: Path,
                            original_filename: str | None = None) -> dict[str, Any]:
    job_dir = settings.WORK_DIR / job_id
    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        storage = get_storage()
        job_store.update_job(job_id, status="processing", progress=5)
        model = get_model()
        sample_rate = int(getattr(model, "samplerate", settings.SAMPLE_RATE))
        mixture, decoded_path = decode_audio_file(Path(local_input_path), job_dir, sample_rate)

        extension = Path(original_filename or local_input_path).suffix.lower()
        input_key = f"uploads/{job_id}/original{extension if extension in _CONTENT_TYPES else '.bin'}"
        input_url = storage.upload_file_and_get_sas(Path(local_input_path), input_key,
                                                    _CONTENT_TYPES.get(extension, "application/octet-stream"))
        job_store.update_job(job_id, status="processing", progress=20, input_url=input_url)

        job_store.update_job(job_id, status="processing", progress=30)
        with _inference_lock, torch.inference_mode():
            estimates = overlap_add(model=model, mixture=mixture,
                                    segment_seconds=settings.SEGMENT_SECONDS,
                                    overlap=settings.OVERLAP, device=settings.DEVICE)
        expected_shape = (len(settings.STEMS), 2, mixture.shape[-1])
        if tuple(estimates.shape) != expected_shape or not torch.isfinite(estimates).all():
            raise ValueError("Model output shape or samples are invalid.")
        job_store.update_job(job_id, status="processing", progress=80)

        gain = export_pcm_stems(estimates, job_dir, settings.STEMS, sample_rate)
        urls = {}
        for source in settings.STEMS:
            path = job_dir / f"{source}.wav"
            urls[f"{source}.wav"] = storage.upload_file_and_get_sas(
                path, f"outputs/{job_id}/{source}.wav", "audio/wav")
        return job_store.update_job(job_id, status="done", progress=100,
                                    stems=urls, result_urls=urls,
                                    sample_rate=sample_rate, frames=int(mixture.shape[-1]),
                                    pcm16_common_gain=gain, error=None)
    except Exception as exc:
        # Do not let a secondary storage failure mask the original failure or leak
        # a traceback to the mobile client. Logs retain the exception server-side.
        import logging
        logging.getLogger(__name__).exception("Separation job %s failed", job_id)
        try:
            return job_store.update_job(job_id, status="failed", error=str(exc)[:500])
        except Exception:
            logging.getLogger(__name__).exception("Could not persist failure state for job %s", job_id)
            return {"job_id": job_id, "status": "failed", "error": "Không thể lưu trạng thái tác vụ."}
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)

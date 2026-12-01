"""FastAPI endpoints consumed by the Layor Android client."""
from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.cloud_storage import get_storage
from app.config import settings
from app.job_store import job_store
from app.model_loader import get_model, get_model_metadata
from app.pipeline import process_separation_job

logger = logging.getLogger(__name__)
MODEL_LOAD_ERROR: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global MODEL_LOAD_ERROR
    try:
        get_model()
        MODEL_LOAD_ERROR = None
    except Exception as exc:
        logger.exception("Model failed to load during startup")
        MODEL_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION, lifespan=lifespan)


@app.get("/health")
def health_check():
    metadata = get_model_metadata()
    ready = MODEL_LOAD_ERROR is None
    result = {"status": "ok" if ready else "model_error", "ready": ready,
              "device": settings.DEVICE, "storage": settings.STORAGE_BACKEND,
              "model": metadata, "model_error": MODEL_LOAD_ERROR}
    return JSONResponse(result, status_code=200 if ready else 503)


async def _stage_upload(file: UploadFile, destination: Path) -> int:
    total = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > settings.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Tệp vượt quá giới hạn dung lượng.")
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if total == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Tệp tải lên đang trống.")
    return total


@app.post("/separate")
@app.post("/api/separate")
async def separate_audio_endpoint(background_tasks: BackgroundTasks,
                                  file: UploadFile = File(...),
                                  wait: bool = Query(False)):
    if MODEL_LOAD_ERROR is not None:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng.")
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
    extension = Path(file.filename).suffix.lower()
    if extension not in {".wav", ".mp3", ".flac", ".m4a"}:
        raise HTTPException(status_code=415, detail="Chỉ hỗ trợ WAV, MP3, FLAC và M4A.")

    job_id = str(uuid.uuid4())
    job_dir = settings.WORK_DIR / job_id
    input_path = job_dir / f"input{extension}"
    try:
        await _stage_upload(file, input_path)
        job_store.create_job(job_id, Path(file.filename).name)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        logger.exception("Could not create separation job")
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=503, detail="Không thể tạo tác vụ lưu trữ.") from exc
    finally:
        await file.close()

    if wait:
        return process_separation_job(job_id, input_path, file.filename)
    background_tasks.add_task(process_separation_job, job_id, input_path, file.filename)
    return job_store.get_job(job_id)


@app.get("/status/{job_id}")
@app.get("/jobs/{job_id}")
@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    try:
        job = job_store.get_job(job_id)
    except Exception as exc:
        logger.exception("Could not read status for job %s", job_id)
        raise HTTPException(status_code=503, detail="Không thể đọc trạng thái tác vụ.") from exc
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return job


@app.get("/files/{blob_path:path}")
def get_local_file(blob_path: str):
    if settings.STORAGE_BACKEND != "local":
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp.")
    try:
        path = get_storage().file_path(blob_path)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp.") from None
    return FileResponse(path, media_type="audio/wav", filename=Path(blob_path).name)

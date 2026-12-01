"""Durable job state; storage is authoritative across containers/restarts."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.cloud_storage import get_storage


class JobStore:
    def __init__(self, storage_factory=get_storage):
        self._storage_factory = storage_factory

    def create_job(self, job_id: str, filename: str) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        job = {"job_id": job_id, "filename": filename, "status": "pending", "progress": 0,
               "created_at": now, "updated_at": now, "input_url": None, "stems": {},
               "result_urls": {}, "error": None}
        self._storage_factory().save_job_state(job_id, job)
        return job

    def update_job(self, job_id: str, **kwargs: Any) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Không tìm thấy job {job_id}")
        job.update(kwargs)
        job["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._storage_factory().save_job_state(job_id, job)
        return job

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        # Always refresh active and terminal jobs: SAS links can expire and another
        # Modal container may have advanced the state since this process last read it.
        return self._storage_factory().load_job_state(job_id)


job_store = JobStore()

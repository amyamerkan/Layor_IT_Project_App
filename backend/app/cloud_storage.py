"""Storage adapters for developer-local runs and the Azure deployment."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from app.config import settings


class LocalFileStorage:
    def __init__(self, root: Path | None = None):
        self.root = (root or settings.STORAGE_DIR).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Invalid storage key")
        return path

    def upload_file_and_get_sas(self, local_path: Path, blob_path: str,
                                content_type: str = "audio/wav") -> str:
        del content_type
        target = self._path(blob_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(local_path).read_bytes())
        return f"{settings.PUBLIC_BASE_URL}/files/{quote(blob_path, safe='/')}" if settings.PUBLIC_BASE_URL else f"/files/{quote(blob_path, safe='/')}"

    def save_job_state(self, job_id: str, data: dict[str, Any]) -> None:
        target = self._path(f"jobs/{job_id}/status.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)

    def load_job_state(self, job_id: str) -> dict[str, Any] | None:
        path = self._path(f"jobs/{job_id}/status.json")
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def file_path(self, blob_path: str) -> Path:
        path = self._path(blob_path)
        if not path.is_file():
            raise FileNotFoundError(blob_path)
        return path


class AzureBlobStorage:
    def __init__(self):
        if not settings.AZURE_STORAGE_CONNECTION_STRING:
            raise ValueError("Thiếu AZURE_STORAGE_CONNECTION_STRING")
        from azure.storage.blob import BlobServiceClient

        self.client = BlobServiceClient.from_connection_string(settings.AZURE_STORAGE_CONNECTION_STRING)
        self.container_name = settings.AZURE_CONTAINER_NAME
        container = self.client.get_container_client(self.container_name)
        if not container.exists():
            container.create_container()

    def upload_file_and_get_sas(self, local_path: Path, blob_path: str,
                                content_type: str = "audio/wav") -> str:
        from azure.storage.blob import BlobSasPermissions, ContentSettings, generate_blob_sas

        blob = self.client.get_blob_client(container=self.container_name, blob=blob_path)
        with Path(local_path).open("rb") as handle:
            blob.upload_blob(handle, overwrite=True,
                             content_settings=ContentSettings(content_type=content_type))
        credential = self.client.credential
        account_key = getattr(credential, "account_key", None)
        if not account_key:
            raise RuntimeError("Azure SAS generation requires a storage account key credential")
        token = generate_blob_sas(
            account_name=self.client.account_name,
            container_name=self.container_name,
            blob_name=blob_path,
            account_key=account_key,
            permission=BlobSasPermissions(read=True),
            expiry=datetime.now(timezone.utc) + timedelta(hours=settings.AZURE_SAS_EXPIRY_HOURS),
        )
        return f"{blob.url}?{token}"

    def save_job_state(self, job_id: str, data: dict[str, Any]) -> None:
        from azure.storage.blob import ContentSettings

        blob = self.client.get_blob_client(container=self.container_name, blob=f"jobs/{job_id}/status.json")
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        blob.upload_blob(payload, overwrite=True,
                         content_settings=ContentSettings(content_type="application/json"))

    def load_job_state(self, job_id: str) -> dict[str, Any] | None:
        blob = self.client.get_blob_client(container=self.container_name, blob=f"jobs/{job_id}/status.json")
        try:
            return json.loads(blob.download_blob().readall().decode("utf-8"))
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise


_storage_instance: LocalFileStorage | AzureBlobStorage | None = None


def get_storage():
    global _storage_instance
    if _storage_instance is None:
        _storage_instance = LocalFileStorage() if settings.STORAGE_BACKEND == "local" else AzureBlobStorage()
    return _storage_instance

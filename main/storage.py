"""Object storage for uploads, job state and finished archives.

Two backends behind one interface:
- `GCSStorage`: this project's own Google Cloud Storage bucket (production, credentials from env).
- `LocalStorage`: a folder on disk (tests and local development without cloud access).

Layout (all under one prefix, `colorization/` by default):

    raw/<job_id>/<original file name>        the uploaded ZIP/CBZ, name kept byte for byte
    colored/<job_id>/<original file name>    the colored archive, same name as the upload
    jobs/<job_id>/job.json                   job state (written on state changes only)
    jobs/<job_id>/chunks/<n>.zip             colored pages of one finished GPU call (resume points)

File names are never sanitized: `[Urakan] Tomo Mama [English].zip` stays exactly that in the
bucket and in the download. Only path separators and control characters are rejected.
"""

from __future__ import annotations

import base64
import json
import logging
import shutil
import time
import unicodedata
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

log = logging.getLogger(__name__)


class StorageError(RuntimeError):
    pass


def check_file_name(name: str) -> str:
    """Return `name` unchanged if it is safe as the last part of an object key, else raise.
    Brackets, spaces, unicode, etc. are all fine; only separators and control characters are not."""
    if not name or name in {".", ".."}:
        raise StorageError("File name is empty.")
    if "/" in name or "\\" in name:
        raise StorageError(f"File name must not contain path separators: {name!r}")
    if any(unicodedata.category(c) == "Cc" for c in name):
        raise StorageError(f"File name contains control characters: {name!r}")
    if len(name.encode()) > 512:
        raise StorageError("File name is too long (max 512 bytes).")
    return name


COLORED_SUFFIX = " (colored)"


def colored_name(file_name: str) -> str:
    """Download name for a colored archive, so it doesn't collide with the original:
    `[Group] Title v01.cbz` -> `[Group] Title v01 (colored).cbz`. Only the name the browser
    saves changes; the object key keeps the original name."""
    stem, dot, ext = file_name.rpartition(".")
    if not dot or not stem:  # no extension, or a dotfile such as ".cbz"
        return file_name + COLORED_SUFFIX
    if stem.endswith(COLORED_SUFFIX):
        return file_name
    return f"{stem}{COLORED_SUFFIX}.{ext}"


def content_disposition(file_name: str) -> str:
    """`attachment` header that keeps the exact name in every browser (RFC 6266 / 5987):
    an ASCII fallback plus the UTF-8 `filename*` form that modern browsers prefer."""
    fallback = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in file_name)
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(file_name, safe='')}"


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    created: float  # unix time


class Storage(Protocol):
    prefix: str

    def upload_file(self, key: str, path: Path, content_type: str | None = None) -> None: ...
    def download_file(self, key: str, path: Path) -> None: ...
    def write_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None: ...
    def read_bytes(self, key: str) -> bytes | None: ...
    def list(self, prefix: str) -> list[str]: ...
    def list_objects(self, prefix: str) -> list[ObjectInfo]: ...
    def size(self, key: str) -> int | None: ...
    def delete(self, key: str) -> bool: ...
    def delete_prefix(self, prefix: str) -> int: ...
    def download_url(self, key: str, file_name: str, ttl: timedelta) -> str: ...
    def usage_bytes(self) -> int: ...


class Layout:
    """Object keys for one job. Keeps the key scheme in one place."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix.strip("/")

    def raw(self, job_id: str, file_name: str) -> str:
        return f"{self.prefix}/raw/{job_id}/{check_file_name(file_name)}"

    def colored(self, job_id: str, file_name: str) -> str:
        return f"{self.prefix}/colored/{job_id}/{check_file_name(file_name)}"

    def job(self, job_id: str) -> str:
        return f"{self.prefix}/jobs/{job_id}/job.json"

    def jobs_root(self) -> str:
        return f"{self.prefix}/jobs/"

    def chunks(self, job_id: str) -> str:
        return f"{self.prefix}/jobs/{job_id}/chunks/"

    def chunk(self, job_id: str, n: int) -> str:
        return f"{self.chunks(job_id)}{n:05d}.zip"

    def skin_references(self) -> str:
        """Colored pages with natural bare skin, used by every job (see `main.jobs.Worker`). Kept out of
        the bucket's 30-day lifecycle rule, which only covers raw/, jobs/ and colored/."""
        return f"{self.prefix}/references/skin/"

    def job_prefixes(self, job_id: str) -> list[str]:
        return [f"{self.prefix}/{part}/{job_id}/" for part in ("raw", "colored", "jobs")]


def read_json(storage: Storage, key: str) -> dict | None:
    data = storage.read_bytes(key)
    return None if data is None else json.loads(data)


def write_json(storage: Storage, key: str, value: dict) -> None:
    storage.write_bytes(key, json.dumps(value, indent=2, ensure_ascii=False).encode(), "application/json")


class LocalStorage:
    """Folder-backed storage with the same key scheme. `download_url` returns a file:// URL."""

    def __init__(self, root: Path, prefix: str = "colorization") -> None:
        self.root = Path(root)
        self.prefix = prefix

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise StorageError(f"Key escapes the storage root: {key!r}")
        return path

    def upload_file(self, key: str, path: Path, content_type: str | None = None) -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    def download_file(self, key: str, path: Path) -> None:
        src = self._path(key)
        if not src.is_file():
            raise StorageError(f"Not found: {key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, path)

    def write_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)

    def read_bytes(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None

    def list(self, prefix: str) -> list[str]:
        base = self._path(prefix.rstrip("/")) if prefix.strip("/") else self.root
        if not base.exists():
            return []
        root = self.root.resolve()
        return sorted(p.resolve().relative_to(root).as_posix() for p in base.rglob("*") if p.is_file())

    def list_objects(self, prefix: str) -> list[ObjectInfo]:
        out = []
        for key in self.list(prefix):
            st = self._path(key).stat()
            out.append(ObjectInfo(key, st.st_size, st.st_mtime))
        return out

    def size(self, key: str) -> int | None:
        path = self._path(key)
        return path.stat().st_size if path.is_file() else None

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if path.is_file():
            path.unlink()
            return True
        return False

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list(prefix)
        for key in keys:
            self._path(key).unlink()
        return len(keys)

    def download_url(self, key: str, file_name: str, ttl: timedelta) -> str:
        return self._path(key).as_uri()

    def usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file()) if self.root.exists() else 0


class GCSStorage:
    """Google Cloud Storage backend. Credentials: base64 service-account JSON."""

    USAGE_CACHE_SECONDS = 600  # listing the whole bucket costs one list op per 1000 objects

    def __init__(self, bucket: str, credentials_b64: str, prefix: str = "colorization") -> None:
        from google.cloud import storage
        from google.oauth2 import service_account

        try:
            info = json.loads(base64.b64decode(credentials_b64))
        except ValueError as exc:
            raise StorageError("GCP_SERVICE_ACCOUNT_BASE64 is not valid base64 JSON.") from exc
        self._credentials = service_account.Credentials.from_service_account_info(info)
        self._client = storage.Client(credentials=self._credentials, project=self._credentials.project_id)
        self._bucket = self._client.bucket(bucket)
        self.prefix = prefix
        self._usage: tuple[float, int] | None = None

    def upload_file(self, key: str, path: Path, content_type: str | None = None) -> None:
        blob = self._bucket.blob(key)
        blob.upload_from_filename(str(path), content_type=content_type, timeout=600)

    def download_file(self, key: str, path: Path) -> None:
        from google.api_core.exceptions import NotFound

        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._bucket.blob(key).download_to_filename(str(path), timeout=600)
        except NotFound as exc:
            path.unlink(missing_ok=True)
            raise StorageError(f"Not found: {key}") from exc

    def write_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        self._bucket.blob(key).upload_from_string(data, content_type=content_type or "application/octet-stream")

    def read_bytes(self, key: str) -> bytes | None:
        from google.api_core.exceptions import NotFound

        try:
            return self._bucket.blob(key).download_as_bytes()
        except NotFound:
            return None

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self._client.list_blobs(self._bucket, prefix=prefix))

    def list_objects(self, prefix: str) -> list[ObjectInfo]:
        return sorted(
            (
                ObjectInfo(b.name, b.size or 0, b.time_created.timestamp() if b.time_created else 0.0)
                for b in self._client.list_blobs(self._bucket, prefix=prefix)
            ),
            key=lambda o: o.key,
        )

    def size(self, key: str) -> int | None:
        blob = self._bucket.get_blob(key)
        return None if blob is None else blob.size

    def delete(self, key: str) -> bool:
        from google.api_core.exceptions import NotFound

        try:
            self._bucket.blob(key).delete()
            return True
        except NotFound:
            return False

    def delete_prefix(self, prefix: str) -> int:
        if not prefix.strip("/"):
            raise StorageError("Refusing to delete the whole bucket.")
        blobs = list(self._client.list_blobs(self._bucket, prefix=prefix))
        for blob in blobs:
            blob.delete()
        return len(blobs)

    def download_url(self, key: str, file_name: str, ttl: timedelta) -> str:
        """Signed V4 URL that downloads the object under `file_name` (exact, unicode-safe)."""
        return self._bucket.blob(key).generate_signed_url(
            version="v4",
            expiration=ttl,
            method="GET",
            credentials=self._credentials,
            response_disposition=content_disposition(file_name),
        )

    def usage_bytes(self) -> int:
        """Whole-bucket size. The bucket is this project's alone; the 5 GB free tier counts all
        of the billing account's US-region buckets together."""
        now = time.monotonic()
        if self._usage is None or now - self._usage[0] > self.USAGE_CACHE_SECONDS:
            self._usage = (now, sum(b.size or 0 for b in self._client.list_blobs(self._bucket)))
        return self._usage[1]


def from_settings() -> Storage:
    """GCS when credentials are configured, else a local folder (development only)."""
    from main.config import settings

    if settings.gcp_credentials_b64 and settings.gcp_bucket:
        return GCSStorage(settings.gcp_bucket, settings.gcp_credentials_b64, settings.storage_prefix)
    log.warning("GCP credentials not set: local storage at %s (not persistent on a Space)", settings.local_storage)
    return LocalStorage(Path(settings.local_storage), settings.storage_prefix)

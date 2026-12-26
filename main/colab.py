"""Isolated Google Colab GPU fallback (off by default via `COLAB_FALLBACK`).

Used ONLY when `COLAB_FALLBACK=on` and ZeroGPU hits its daily reserve (or returns a quota
error). When `COLAB_FALLBACK` is off (the default), this module is never imported and the Space
runs on ZeroGPU only. To remove Colab permanently if Ultra is canceled, delete this file,
`tests/test_colab.py`, the 3 `colab_*` settings in `main/config.py`, the 4-line hookup in
`main/app.py`, and `websocket-client` from `requirements.txt` / `pyproject.toml`.

Implements the HF Space-to-Space shared Colab GPU pool contract (v2):
- Authenticates in-memory with `COLAB_OAUTH_TOKEN_JSON` (no OS keyring, nothing written to disk).
- Discovers any running GPU VM via `list_assignments()` before calling `assign()`.
- Protects manual browser notebooks via `/content/pool/managed.json` (never hijacks or stops them).
- Coordinates turns with other Spaces (e.g. Manga-Translator-OCR) via `/content/pool/gpu.lock`
  (`fcntl.flock`) and `/content/pool/leases/<project>.json` inside the shared VM.
- Runs Cobra inside an isolated venv (`/content/venvs/colorizer`) in a child process whose PID is
  kept in `/content/colorizer/worker.pid`; kills it on handoff when another project has a live
  lease so 100 % of T4 VRAM (15.6 GB) is freed, and keeps it hot across own consecutive batches.
- Shuts the managed VM down after `COLAB_IDLE_STOP_SECONDS` only when 0 live leases remain.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urljoin, urlparse

import requests
from PIL import Image

from main.jobs import GpuClient, GpuResult, JobOptions, QuotaExceeded, quota_retry_after
from main.storage import Storage

log = logging.getLogger(__name__)

COLAB_DOMAIN = "https://colab.research.google.com"
TUN_ENDPOINT = "/tun/m"
XSSI_PREFIX = ")]}'\n"
PROJECT_NAME = "colorizer"
POOL_MARKER = "manga-colab-pool"
LEASE_TTL_SECONDS = 180
UPLOAD_CHUNK_BYTES = 3 * 1024 * 1024  # 3 MiB per Jupyter Contents API chunk
DEFAULT_SPACE_REPO = "kaushikpaul/manga-colorization"
# Shared circuit breaker at the GCS bucket root (NOT under STORAGE_PREFIX) so both
# `Manga-Colorization` and `Manga-Translator-OCR` stop calling Colab immediately on refusal.
REFUSED_KEY = "colab-pool/refused.json"
REFUSED_CACHE_SECONDS = 30.0
COLAB_PAUSED_MESSAGE = "Colab paused after refusal — check Colab in browser"

# Packages needed on the Colab VM to run Cobra (`main/colorizer/cobra.py`) in an isolated venv.
# Matches `requirements.txt` pins without Space-only CPU/GCS/Gradio dependencies.
COLAB_COBRA_REQS = (
    "torch==2.8.0",
    "torchvision==0.23.0",
    "transformers==4.57.3",
    "huggingface_hub>=0.34,<1.0",
    "accelerate==1.10.1",
    "peft==0.17.1",
    "safetensors>=0.4",
    "sentencepiece",
    "einops",
    "numpy<2.3",
    "opencv-python-headless",
    "Pillow",
    "importlib_metadata",
    "regex",
    "python-dotenv",
)


class ColabError(RuntimeError):
    """Base error for Colab runtime failures."""


class TooManyAssignmentsError(ColabError):
    """Colab returned HTTP 412 (account concurrent GPU limit reached)."""


class ColabUnavailableError(ColabError):
    """Colab cannot provide a usable managed GPU right now (manual VM, 412/503, auth)."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ColabRefusedError(ColabUnavailableError):
    """Colab refused allocation (503/403/outcome:5/DENYLISTED/unexpected assign failure).
    Trips the shared `colab-pool/refused.json` circuit breaker until manually cleared."""


def _utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if ts is None else ts))


def _gcs_storage_from_env() -> Storage | None:
    creds_b64 = os.environ.get("GCP_SERVICE_ACCOUNT_BASE64", "").strip()
    bucket = os.environ.get("GCP_BUCKET_NAME", "").strip()
    if not creds_b64 or not bucket:
        return None
    from main.storage import GCSStorage

    return GCSStorage(bucket, creds_b64)


class ColabRefusalBreaker:
    """Shared circuit breaker backed by `colab-pool/refused.json` at the GCS bucket root
    (NOT under `STORAGE_PREFIX`), with a local file fallback in `work_dir` for local/test runs."""

    def __init__(
        self,
        storage: Storage | None = None,
        work_dir: Path | str | None = None,
        cache_seconds: float = REFUSED_CACHE_SECONDS,
        use_env_gcs: bool = False,
    ) -> None:
        self._storage = storage
        self._work_dir = Path(work_dir) if work_dir is not None else None
        self._cache_seconds = max(0.0, cache_seconds)
        self._use_env_gcs = use_env_gcs
        self._lock = threading.Lock()
        self._cache: tuple[float, dict[str, Any] | None] | None = None
        self._logged_paused = False

    def _backend_storage(self) -> Storage | None:
        if self._storage is not None:
            return self._storage
        if self._use_env_gcs:
            self._storage = _gcs_storage_from_env()
            self._use_env_gcs = False
        return self._storage

    @property
    def local_path(self) -> Path:
        base = (
            self._work_dir
            if self._work_dir is not None
            else Path(os.environ.get("WORK_DIR", "/tmp/manga-colorizer"))
        )
        return base / REFUSED_KEY

    def _read_raw(self) -> bytes | None:
        st = self._backend_storage()
        if st is not None:
            return st.read_bytes(REFUSED_KEY)
        p = self.local_path
        return p.read_bytes() if p.is_file() else None

    def _write_raw(self, data: bytes) -> None:
        st = self._backend_storage()
        if st is not None:
            st.write_bytes(REFUSED_KEY, data, "application/json")
            return
        p = self.local_path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)

    def _delete_raw(self) -> bool:
        st = self._backend_storage()
        if st is not None:
            return st.delete(REFUSED_KEY)
        p = self.local_path
        if p.is_file():
            p.unlink()
            return True
        return False

    def check(self, force: bool = False) -> dict[str, Any] | None:
        """Return the `colab-pool/refused.json` payload dict if locked, else None."""
        now = time.monotonic()
        with self._lock:
            if not force and self._cache is not None and now - self._cache[0] < self._cache_seconds:
                return dict(self._cache[1]) if self._cache[1] is not None else None
        try:
            raw = self._read_raw()
        except Exception as exc:
            log.warning("Could not read %s: %s", REFUSED_KEY, exc)
            if force:
                raise ColabUnavailableError(f"Could not verify {REFUSED_KEY}: {exc}") from exc
            with self._lock:
                cached = self._cache[1] if self._cache is not None else None
            return dict(cached) if cached is not None else None
        if raw is None:
            payload = None
        else:
            try:
                parsed = json.loads(raw)
                payload = parsed if isinstance(parsed, dict) else {"reason": str(parsed)}
            except ValueError:
                payload = {
                    "timestamp": "",
                    "source": "unknown",
                    "status_code": None,
                    "reason": "Malformed refused.json",
                }
        with self._lock:
            self._cache = (time.monotonic(), payload)
            if payload is not None and not self._logged_paused:
                self._logged_paused = True
                log.warning(
                    "Colab fallback paused due to %s (source=%s, status=%s, timestamp=%s, reason=%s)",
                    REFUSED_KEY,
                    payload.get("source"),
                    payload.get("status_code"),
                    payload.get("timestamp"),
                    payload.get("reason"),
                )
            elif payload is None:
                self._logged_paused = False
        return dict(payload) if payload is not None else None

    def write(
        self,
        status_code: int | None,
        reason: str,
        source: str = PROJECT_NAME,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Write `colab-pool/refused.json` immediately and update cache."""
        payload: dict[str, Any] = {
            "timestamp": timestamp or _utc_iso(),
            "source": source,
            "status_code": status_code,
            "reason": str(reason)[:500],
        }
        data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        try:
            self._write_raw(data)
        except Exception as exc:
            log.error("Failed to persist %s (keeping in-memory lock active): %s", REFUSED_KEY, exc)
        with self._lock:
            self._cache = (time.monotonic(), payload)
            self._logged_paused = True
        log.error(
            "Colab circuit breaker tripped — wrote %s (source=%s, status=%s, reason=%s). "
            "Colab fallback paused until manually cleared after checking %s",
            REFUSED_KEY,
            payload["source"],
            payload["status_code"],
            payload["reason"],
            COLAB_DOMAIN,
        )
        return dict(payload)

    def clear(self) -> bool:
        """Delete `colab-pool/refused.json` and clear the in-memory cache."""
        deleted = self._delete_raw()
        with self._lock:
            self._cache = (time.monotonic(), None)
            self._logged_paused = False
        log.info("Colab circuit breaker cleared (%s deleted=%s); Colab fallback resumed", REFUSED_KEY, deleted)
        return deleted


def check_refusal(
    storage: Storage | None = None,
    work_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Read `colab-pool/refused.json` from bucket root (or local `work_dir` fallback)."""
    breaker = ColabRefusalBreaker(
        storage=storage, work_dir=work_dir, cache_seconds=0.0, use_env_gcs=(storage is None and work_dir is None)
    )
    return breaker.check(force=True)


def write_refusal(
    status_code: int | None,
    reason: str,
    source: str = PROJECT_NAME,
    storage: Storage | None = None,
    work_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Write `colab-pool/refused.json` at bucket root (or local `work_dir` fallback)."""
    breaker = ColabRefusalBreaker(
        storage=storage, work_dir=work_dir, cache_seconds=0.0, use_env_gcs=(storage is None and work_dir is None)
    )
    return breaker.write(status_code=status_code, reason=reason, source=source)


def clear_refusal(
    storage: Storage | None = None,
    work_dir: Path | str | None = None,
) -> bool:
    """Delete `colab-pool/refused.json` at bucket root (or local `work_dir` fallback)."""
    breaker = ColabRefusalBreaker(
        storage=storage, work_dir=work_dir, cache_seconds=0.0, use_env_gcs=(storage is None and work_dir is None)
    )
    return breaker.clear()


def _assign_refusal_reason(data: dict[str, Any]) -> str | None:
    outcome = data.get("outcome")
    if outcome == 5 or str(outcome).upper() == "DENYLISTED":
        return f"Colab assign refused (outcome={outcome})"
    if "DENYLISTED" in json.dumps(data).upper():
        return "Colab assign refused (DENYLISTED)"
    return None


@dataclass(frozen=True)
class ColabAssignment:
    endpoint: str
    accelerator: str
    variant: int  # 0=DEFAULT, 1=GPU, 2=TPU
    url: str
    token: str
    expires_in: int = 3600


def _uuid_to_nbh(val: uuid.UUID) -> str:
    s = str(val).replace("-", "_")
    return s + "." * (44 - len(s))


def _strip_xssi(text: str) -> str:
    return text[len(XSSI_PREFIX) :] if text.startswith(XSSI_PREFIX) else text


def _authorized_session(token_json: str):
    """Build an in-memory Google AuthorizedSession from OAuth user JSON (no OS keyring)."""
    from google.auth.transport.requests import AuthorizedSession, Request
    from google.oauth2.credentials import Credentials

    info = json.loads(token_json)
    creds = Credentials.from_authorized_user_info(info)
    if not creds.valid and creds.refresh_token:
        creds.refresh(Request())
    return AuthorizedSession(creds)


class ColabApi:
    """Minimal client for Google Colab's Tunnel API (list / assign / unassign)."""

    def __init__(
        self,
        token_json: str,
        timeout: float = 60.0,
        breaker: ColabRefusalBreaker | None = None,
    ) -> None:
        self._token_json = token_json
        self._timeout = timeout
        self._breaker = breaker
        self._session = None
        self._lock = threading.Lock()

    def _get_session(self):
        with self._lock:
            if self._session is None:
                self._session = _authorized_session(self._token_json)
            return self._session

    def _request(
        self,
        path: str,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        url = urljoin(COLAB_DOMAIN, path)
        req_params = dict(params or {})
        req_params["authuser"] = "0"
        req_headers = {
            "Accept": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
            **(headers or {}),
        }
        kwargs: dict[str, Any] = {"headers": req_headers, "params": req_params, "timeout": self._timeout}
        if method.upper() == "POST":
            kwargs["data"] = b"{}"
        try:
            resp = self._get_session().request(method, url, **kwargs)
        except Exception as exc:
            raise ColabUnavailableError(f"Colab API request failed: {exc}") from exc
        if resp.status_code == 412:
            raise TooManyAssignmentsError(f"Colab refused allocation (HTTP 412): {resp.text[:200]}")
        if resp.status_code in (401, 403):
            with self._lock:
                self._session = None
            snippet = resp.text[:200].strip()
            detail = f": {snippet}" if snippet else ""
            raise ColabUnavailableError(
                f"Colab auth error (HTTP {resp.status_code}){detail}", status_code=resp.status_code
            )
        if not resp.ok:
            raise ColabUnavailableError(
                f"Colab API HTTP {resp.status_code}: {resp.text[:200]}", status_code=resp.status_code
            )
        body = _strip_xssi(resp.text).strip()
        return json.loads(body) if body else {}

    def list_assignments(self) -> list[ColabAssignment]:
        data = self._request(f"{TUN_ENDPOINT}/assignments")
        out = []
        for item in data.get("assignments") or []:
            proxy = item.get("runtimeProxyInfo") or {}
            if not proxy.get("url") or not proxy.get("token"):
                continue
            out.append(
                ColabAssignment(
                    endpoint=str(item["endpoint"]),
                    accelerator=str(item.get("accelerator", "NONE")),
                    variant=int(item.get("variant", 0)),
                    url=str(proxy["url"]),
                    token=str(proxy["token"]),
                    expires_in=int(proxy.get("tokenExpiresInSeconds", 3600)),
                )
            )
        return out

    def assign(self, accelerator: str = "T4") -> ColabAssignment:
        if self._breaker is not None:
            existing = self._breaker.check(force=True)
            if existing is not None:
                reason = existing.get("reason") or f"{REFUSED_KEY} present"
                log.warning(
                    "Skipping Colab assign(): %s is active (source=%s, reason=%s)",
                    REFUSED_KEY,
                    existing.get("source"),
                    reason,
                )
                raise ColabRefusedError(
                    f"{COLAB_PAUSED_MESSAGE} ({reason})",
                    status_code=existing.get("status_code"),
                )
        nbh = _uuid_to_nbh(uuid.uuid4())
        params = {"nbh": nbh, "variant": "GPU", "accelerator": accelerator}
        try:
            first = self._request(f"{TUN_ENDPOINT}/assign", method="GET", params=params)
            refused = _assign_refusal_reason(first)
            if refused:
                raise ColabUnavailableError(refused, status_code=200)
            if "endpoint" in first and "runtimeProxyInfo" in first:
                proxy = first["runtimeProxyInfo"]
                return ColabAssignment(
                    endpoint=str(first["endpoint"]),
                    accelerator=accelerator,
                    variant=1,
                    url=str(proxy["url"]),
                    token=str(proxy["token"]),
                    expires_in=int(proxy.get("tokenExpiresInSeconds", 3600)),
                )
            xsrf = first.get("token")
            if not xsrf:
                raise ColabUnavailableError(
                    "Colab assign GET returned neither assignment nor XSRF token",
                    status_code=200,
                )
            posted = self._request(
                f"{TUN_ENDPOINT}/assign",
                method="POST",
                headers={"X-Goog-Colab-Token": xsrf},
                params=params,
            )
            refused = _assign_refusal_reason(posted)
            if refused:
                raise ColabUnavailableError(refused, status_code=200)
            proxy = posted.get("runtimeProxyInfo") or {}
            if not posted.get("endpoint") or not proxy.get("url") or not proxy.get("token"):
                raise ColabUnavailableError(
                    f"Unexpected Colab assign response: {list(posted)}",
                    status_code=200,
                )
            return ColabAssignment(
                endpoint=str(posted["endpoint"]),
                accelerator=str(posted.get("accelerator", accelerator)),
                variant=int(posted.get("variant", 1)),
                url=str(proxy["url"]),
                token=str(proxy["token"]),
                expires_in=int(proxy.get("tokenExpiresInSeconds", 3600)),
            )
        except TooManyAssignmentsError:
            raise
        except ColabRefusedError:
            raise
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            reason = str(exc) or type(exc).__name__
            if self._breaker is not None:
                self._breaker.write(status_code=status_code, reason=reason, source=PROJECT_NAME)
            raise ColabRefusedError(reason, status_code=status_code) from exc

    def unassign(self, endpoint: str) -> None:
        first = self._request(f"{TUN_ENDPOINT}/unassign/{endpoint}", method="GET")
        xsrf = first.get("token", "")
        self._request(
            f"{TUN_ENDPOINT}/unassign/{endpoint}",
            method="POST",
            headers={"X-Goog-Colab-Token": xsrf},
        )


class JupyterClient:
    """Talks directly to a Colab VM's Jupyter server (REST Contents + WebSocket kernel)."""

    def __init__(self, url: str, token: str, timeout: tuple[float, float] = (30.0, 300.0)) -> None:
        self.base_url = url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._headers = {
            "X-Colab-Client-Agent": "colab-cli",
            "X-Colab-Runtime-Proxy-Token": self.token,
        }

    def _params(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        out = {"authuser": "0", "colab-runtime-proxy-token": self.token}
        if extra:
            out.update(extra)
        return out

    def create_kernel(self) -> str:
        resp = requests.post(
            f"{self.base_url}/api/kernels",
            params=self._params(),
            headers=self._headers,
            json={"name": "python3"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return str(resp.json()["id"])

    def delete_kernel(self, kernel_id: str) -> None:
        try:
            requests.delete(
                f"{self.base_url}/api/kernels/{kernel_id}",
                params=self._params(),
                headers=self._headers,
                timeout=15.0,
            )
        except Exception:
            pass

    def execute(self, kernel_id: str, code: str, timeout: float = 600.0) -> str:
        """Execute `code` in `kernel_id`, returning stdout. Raises ColabError on kernel/Python error."""
        import websocket

        parsed = urlparse(self.base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        session_id = uuid.uuid4().hex
        query = urlencode(
            {"session_id": session_id, "token": self.token, "colab-runtime-proxy-token": self.token}
        )
        ws_url = f"{ws_scheme}://{parsed.netloc}{parsed.path}/api/kernels/{kernel_id}/channels?{query}"
        headers = [f"{k}: {v}" for k, v in self._headers.items()]
        ws = websocket.create_connection(ws_url, header=headers, timeout=30.0)
        try:
            msg_id = uuid.uuid4().hex
            req = {
                "header": {
                    "msg_id": msg_id,
                    "username": "colorizer",
                    "session": session_id,
                    "msg_type": "execute_request",
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "content": {
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                    "stop_on_error": True,
                },
                "buffers": [],
                "channel": "shell",
            }
            ws.send(json.dumps(req))
            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            error_info: str | None = None
            idle = False
            reply_ok: bool | None = None
            deadline = time.monotonic() + timeout
            ws.settimeout(5.0)
            while not (idle and reply_ok is not None):
                if time.monotonic() > deadline:
                    raise ColabError(f"Colab kernel execution timed out after {timeout:.0f}s")
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    try:
                        ws.ping()
                    except Exception:
                        pass
                    continue
                except websocket.WebSocketException as exc:
                    raise ColabError(f"Colab websocket closed: {exc}") from exc
                msg = _decode_ws_msg(raw)
                if not msg:
                    continue
                msg_type = (msg.get("header") or {}).get("msg_type")
                parent_id = (msg.get("parent_header") or {}).get("msg_id")
                content = msg.get("content") or {}
                if msg_type == "status" and content.get("execution_state") in ("dead", "restarting"):
                    raise ColabError(f"Colab kernel became {content.get('execution_state')}")
                if parent_id != msg_id:
                    continue
                if msg_type == "stream":
                    text = str(content.get("text", ""))
                    if content.get("name") == "stderr":
                        stderr_parts.append(text)
                    else:
                        stdout_parts.append(text)
                elif msg_type == "error":
                    ename = content.get("ename", "Error")
                    evalue = content.get("evalue", "")
                    error_info = f"{ename}: {evalue}"
                elif msg_type == "status" and content.get("execution_state") == "idle":
                    idle = True
                elif msg_type == "execute_reply":
                    reply_ok = content.get("status") == "ok"
                    if not reply_ok and not error_info:
                        error_info = f"{content.get('ename', 'Error')}: {content.get('evalue', '')}"
            if error_info or not reply_ok:
                tail = "".join(stderr_parts)[-400:]
                raise ColabError(f"Colab execution failed: {error_info or 'error'} {tail}".strip())
            return "".join(stdout_parts)
        finally:
            try:
                ws.close()
            except Exception:
                pass

    def upload_bytes(self, remote_path: str, data: bytes) -> None:
        quoted = quote(remote_path.strip("/"), safe="/")
        url = f"{self.base_url}/api/contents/{quoted}"
        name = remote_path.rsplit("/", 1)[-1]
        if len(data) <= UPLOAD_CHUNK_BYTES:
            chunks = [(1, data)]
        else:
            raw_chunks = [data[i : i + UPLOAD_CHUNK_BYTES] for i in range(0, len(data), UPLOAD_CHUNK_BYTES)]
            chunks = [
                (-1 if idx == len(raw_chunks) - 1 else idx + 1, part) for idx, part in enumerate(raw_chunks)
            ]
        for chunk_num, part in chunks:
            payload = {
                "name": name,
                "path": remote_path.strip("/"),
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(part).decode("ascii"),
                "chunk": chunk_num,
            }
            resp = requests.put(
                url, params=self._params(), headers=self._headers, json=payload, timeout=self.timeout
            )
            resp.raise_for_status()

    def download_bytes(self, remote_path: str) -> bytes:
        quoted = quote(remote_path.strip("/"), safe="/")
        url = f"{self.base_url}/api/contents/{quoted}"
        resp = requests.get(
            url, params=self._params({"content": "1"}), headers=self._headers, timeout=self.timeout
        )
        resp.raise_for_status()
        payload = resp.json()
        content = payload.get("content", "")
        if payload.get("format") == "base64":
            return base64.b64decode(content)
        return str(content).encode("utf-8")

    def delete_file(self, remote_path: str) -> None:
        quoted = quote(remote_path.strip("/"), safe="/")
        url = f"{self.base_url}/api/contents/{quoted}"
        try:
            requests.delete(url, params=self._params(), headers=self._headers, timeout=30.0)
        except Exception:
            pass


def _decode_ws_msg(raw: str | bytes) -> dict[str, Any] | None:
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, (bytes, bytearray)) and len(raw) >= 8:
        nbufs = int.from_bytes(raw[0:4], "big")
        if nbufs >= 1 and len(raw) >= 4 * (nbufs + 1):
            start = int.from_bytes(raw[4:8], "big")
            end = int.from_bytes(raw[8:12], "big") if nbufs > 1 else len(raw)
            return json.loads(raw[start:end].decode("utf-8"))
    return None


# ---- Remote scripts executed on the shared Colab VM ----

# Persistent Cobra worker process launched inside `/content/venvs/colorizer`.
# Reads one request at a time from `/content/colorizer/rpc/req.json` and writes `resp_<id>.json`.
_REMOTE_WORKER_SCRIPT = r'''
import hashlib, io, json, os, sys, time, traceback, zipfile
from pathlib import Path

APP_DIR = Path("/content/colorizer/app")
RPC_DIR = Path("/content/colorizer/rpc")
RPC_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(APP_DIR))

import torch
from PIL import Image
from main.colorizer.base import ColorizeParams
from main.colorizer.cobra import CobraColorizer
from main.colorizer.library import load_library

if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available on Colab worker")

model = CobraColorizer()
library = load_library()
lib_embs = {}
ref_embs = {}

WORKER_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
READY = RPC_DIR / "ready"
BUSY = RPC_DIR / "busy"
tmp_ready = READY.with_suffix(".tmp")
tmp_ready.write_text(f"{os.getpid()}:{WORKER_HASH}")
os.replace(tmp_ready, READY)


def _load_list(zf, prefix, count, ext="jpg"):
    out = []
    for i in range(count):
        with zf.open(f"{prefix}/{i:03d}.{ext}") as f:
            out.append(Image.open(f).convert("RGB"))
    return out


def _handle(req):
    in_zip = Path(req["in_zip"])
    out_zip = Path(req["out_zip"])
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with zipfile.ZipFile(in_zip, "r") as zf:
        meta = json.loads(zf.read("meta.json"))
        pages = _load_list(zf, "pages", meta["n_pages"])
        refs = _load_list(zf, "refs", meta["n_refs"])
        chain = _load_list(zf, "chain", meta["n_chain"])
        skin = _load_list(zf, "skin", meta["n_skin"])
        hint_indices = set(meta.get("hint_indices") or [])
        hints = None
        if hint_indices:
            hints = []
            for i in range(meta["n_pages"]):
                if i in hint_indices:
                    with zf.open(f"hints/{i:03d}.png") as f:
                        hints.append(Image.open(f).convert("RGBA"))
                else:
                    hints.append(None)

    params = ColorizeParams(**meta["params"])
    library_sets = tuple(meta.get("library_sets") or ())
    lib_imgs, lib_emb = None, None
    if (params.library_top_k > 0 or params.background_pass) and library_sets:
        for name in library_sets:
            if name not in lib_embs and name in library:
                lib_embs[name] = model.index_library(library[name])
        present = [name for name in library_sets if name in lib_embs]
        if present:
            lib_imgs = [img for name in present for img in library[name]]
            lib_emb = torch.cat([lib_embs[name] for name in present])

    results = model.colorize_batch(
        pages,
        refs,
        params,
        library=lib_imgs,
        library_emb=lib_emb,
        chain_references=chain,
        embedding_cache=ref_embs,
        skin_references=skin,
        hints=hints,
    )
    if len(ref_embs) > 512:
        ref_embs.clear()

    report = {
        "backend": "colab",
        "colab_seconds": round(time.perf_counter() - t0, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu_name": torch.cuda.get_device_name(0),
        "pages": [r.info for r in results],
    }
    tmp_out = out_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_out, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("report.json", json.dumps(report))
        for i, res in enumerate(results):
            buf = io.BytesIO()
            res.image.convert("RGB").save(buf, "JPEG", quality=96, subsampling=0)
            zf.writestr(f"{i:03d}.jpg", buf.getvalue())
    os.replace(tmp_out, out_zip)
    return {"ok": True, "report": report}


REQ_FILE = RPC_DIR / "req.json"
while True:
    if REQ_FILE.exists():
        req_id = ""
        try:
            req = json.loads(REQ_FILE.read_text())
            req_id = str(req.get("id") or "")
            REQ_FILE.unlink(missing_ok=True)
            tmp_busy = BUSY.with_suffix(".tmp")
            tmp_busy.write_text(req_id or "busy")
            os.replace(tmp_busy, BUSY)
            resp = _handle(req)
            resp["id"] = req_id
        except Exception as exc:
            resp = {
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc()[-1000:],
            }
        finally:
            BUSY.unlink(missing_ok=True)
        resp_file = RPC_DIR / (f"resp_{req_id}.json" if req_id else "resp.json")
        tmp = resp_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(resp))
        os.replace(tmp, resp_file)
    time.sleep(0.1)
'''


def _build_check_managed_code(write_if_new: bool, space_id: str, claim_lease: bool = True) -> str:
    return f"""
import json, os, time
from pathlib import Path
pool = Path("/content/pool")
pool.mkdir(parents=True, exist_ok=True)
leases = pool / "leases"
leases.mkdir(exist_ok=True)
managed = pool / "managed.json"
state_f = pool / "state.json"
if {write_if_new!r} and not managed.exists():
    tmp = managed.with_suffix(".tmp")
    tmp.write_text(json.dumps({{
        "managed_by": {POOL_MARKER!r},
        "created_by": {PROJECT_NAME!r},
        "space_id": {space_id!r},
        "created_at": time.time(),
    }}))
    os.replace(tmp, managed)
is_managed = False
if managed.exists():
    try:
        is_managed = json.loads(managed.read_text()).get("managed_by") == {POOL_MARKER!r}
    except Exception:
        pass
stopping = False
if state_f.exists():
    try:
        stopping = bool(json.loads(state_f.read_text()).get("stopping", False))
    except Exception:
        pass
if {claim_lease!r} and is_managed and not stopping:
    lf = leases / "{PROJECT_NAME}.json"
    tmp = lf.with_suffix(".tmp")
    tmp.write_text(json.dumps({{
        "project": "{PROJECT_NAME}",
        "space_id": {space_id!r},
        "updated_at": time.time(),
        "ttl_sec": {LEASE_TTL_SECONDS},
    }}))
    os.replace(tmp, lf)
print(json.dumps({{"managed": is_managed, "stopping": stopping}}))
"""


def _build_bootstrap_code(space_repo: str, space_id: str = "") -> str:
    reqs = " ".join(f"'{r}'" for r in COLAB_COBRA_REQS)
    download_cmd = (
        f'uvx -q --from "huggingface_hub[cli]<1.0" hf download {space_repo}'
        " --repo-type space --local-dir /content/colorizer/app --quiet"
    )
    install_cmd = f"uv pip install -q --python /content/venvs/colorizer/bin/python {reqs}"
    worker_b64 = base64.b64encode(_REMOTE_WORKER_SCRIPT.encode("utf-8")).decode("ascii")
    return f"""
import base64, json, os, subprocess, sys, time
from pathlib import Path

lease_file = Path("/content/pool/leases/{PROJECT_NAME}.json")
lease_file.parent.mkdir(parents=True, exist_ok=True)

def refresh_lease():
    tmp = lease_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({{
        "project": "{PROJECT_NAME}",
        "space_id": {space_id!r},
        "updated_at": time.time(),
        "ttl_sec": {LEASE_TTL_SECONDS},
    }}))
    os.replace(tmp, lease_file)

def sh(cmd):
    refresh_lease()
    p = subprocess.Popen(cmd, shell=True, executable="/bin/bash", stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    while p.poll() is None:
        refresh_lease()
        print(".", end="", flush=True)
        time.sleep(5.0)
    err = p.stderr.read().decode("utf-8", errors="replace") if p.stderr else ""
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({{p.returncode}}): {{cmd[:80]}}\\n{{err[-600:]}}")

root = Path("/content/colorizer")
root.mkdir(parents=True, exist_ok=True)
(root / "rpc").mkdir(exist_ok=True)
venv_py = Path("/content/venvs/colorizer/bin/python")
app_marker = root / "app" / "main" / "colorizer" / "cobra.py"
if not app_marker.exists():
    sh("command -v uv >/dev/null 2>&1 || pip install -q uv")
    sh({download_cmd!r})
if not venv_py.exists():
    sh("command -v uv >/dev/null 2>&1 || pip install -q uv")
    sh("uv venv -q --clear --python 3.12 /content/venvs/colorizer")
    sh({install_cmd!r})

worker_src = base64.b64decode({worker_b64!r})
worker_path = root / "worker.py"
if not worker_path.exists() or worker_path.read_bytes() != worker_src:
    worker_path.write_bytes(worker_src)
refresh_lease()
print("\\nREADY", flush=True)
"""


def _build_run_turn_code(req_id: str, in_zip: str, out_zip: str, space_id: str) -> str:
    return f"""
import fcntl, hashlib, json, os, signal, subprocess, time
from pathlib import Path

pool = Path("/content/pool")
leases = pool / "leases"
leases.mkdir(parents=True, exist_ok=True)
lease_file = leases / "{PROJECT_NAME}.json"
state_file = pool / "state.json"
lock_file = pool / "gpu.lock"
root_dir = Path("/content/colorizer")
worker_path = root_dir / "worker.py"
pid_file = root_dir / "worker.pid"
rpc_dir = root_dir / "rpc"
ready_file = rpc_dir / "ready"
busy_file = rpc_dir / "busy"
req_file = rpc_dir / "req.json"
resp_file = rpc_dir / "resp_{req_id}.json"
log_file = root_dir / "worker.log"
expected_hash = hashlib.sha256(worker_path.read_bytes()).hexdigest()[:16]


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def kill_pid_file(pf):
    if not pf.exists():
        return
    try:
        pid = int(pf.read_text().strip())
    except Exception:
        pf.unlink(missing_ok=True)
        return
    if pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        for _ in range(30):
            if not pid_alive(pid):
                break
            time.sleep(0.2)
        if pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    pf.unlink(missing_ok=True)


def prune_other_leases():
    now = time.time()
    others = []
    for lf in leases.glob("*.json"):
        if lf.stem == "{PROJECT_NAME}":
            continue
        try:
            d = json.loads(lf.read_text())
            if now - float(d.get("updated_at", 0)) > float(d.get("ttl_sec", {LEASE_TTL_SECONDS})):
                lf.unlink(missing_ok=True)
                kill_pid_file(Path(f"/content/{{lf.stem}}/worker.pid"))
                continue
            others.append(lf.stem)
        except Exception:
            lf.unlink(missing_ok=True)
    return others


def refresh_lease():
    write_json(lease_file, {{
        "project": "{PROJECT_NAME}",
        "space_id": {space_id!r},
        "updated_at": time.time(),
        "ttl_sec": {LEASE_TTL_SECONDS},
    }})


refresh_lease()
lf_fd = open(lock_file, "a+")
try:
    while True:
        try:
            fcntl.flock(lf_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            refresh_lease()
            time.sleep(2.0)

    refresh_lease()
    prune_other_leases()
    if state_file.exists():
        try:
            st = json.loads(state_file.read_text())
            if st.get("stopping"):
                raise RuntimeError("POOL_STOPPING")
            last_proj = st.get("last_project")
            if last_proj and last_proj != "{PROJECT_NAME}":
                other_lease = leases / f"{{last_proj}}.json"
                if not other_lease.exists():
                    kill_pid_file(Path(f"/content/{{last_proj}}/worker.pid"))
        except RuntimeError:
            raise
        except Exception:
            pass

    # Ensure persistent Cobra worker subprocess is running, up to date, and idle.
    # If a previous turn aborted mid-batch (`busy` or `req.json` left behind) or `worker.py`
    # changed after a deploy, restart the worker so responses can never go off-by-one.
    worker_pid = None
    if pid_file.exists() and ready_file.exists() and not busy_file.exists() and not req_file.exists():
        try:
            p = int(pid_file.read_text().strip())
            if pid_alive(p) and ready_file.read_text().strip() == f"{{p}}:{{expected_hash}}":
                worker_pid = p
        except Exception:
            pass
    if worker_pid is None:
        kill_pid_file(pid_file)
        ready_file.unlink(missing_ok=True)
        busy_file.unlink(missing_ok=True)
        req_file.unlink(missing_ok=True)
        for stale in rpc_dir.glob("resp*.json"):
            stale.unlink(missing_ok=True)
        for stale_out in root_dir.glob("out_*.zip"):
            if str(stale_out) != {out_zip!r}:
                stale_out.unlink(missing_ok=True)
        lf_out = open(log_file, "ab")
        proc = subprocess.Popen(
            ["/content/venvs/colorizer/bin/python", "-u", "/content/colorizer/worker.py"],
            stdout=lf_out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        pid_file.write_text(str(proc.pid))
        t0 = time.monotonic()
        last_dot = t0
        while not ready_file.exists():
            refresh_lease()
            if proc.poll() is not None:
                tail = log_file.read_text(errors="replace")[-800:] if log_file.exists() else ""
                raise RuntimeError(f"Cobra worker exited during startup ({{proc.returncode}}): {{tail}}")
            now = time.monotonic()
            if now - t0 > 480:
                kill_pid_file(pid_file)
                raise RuntimeError("Cobra worker timed out starting up")
            if now - last_dot >= 15.0:
                print(".", end="", flush=True)
                last_dot = now
            time.sleep(1.0)

    resp_file.unlink(missing_ok=True)
    write_json(req_file, {{"id": {req_id!r}, "in_zip": {in_zip!r}, "out_zip": {out_zip!r}}})
    t0 = time.monotonic()
    last_dot = t0
    try:
        while not resp_file.exists():
            refresh_lease()
            p = int(pid_file.read_text().strip()) if pid_file.exists() else -1
            if p <= 0 or not pid_alive(p):
                tail = log_file.read_text(errors="replace")[-800:] if log_file.exists() else ""
                raise RuntimeError(f"Cobra worker died mid-batch: {{tail}}")
            now = time.monotonic()
            if now - t0 > 900:
                kill_pid_file(pid_file)
                raise RuntimeError("Cobra worker timed out during batch")
            if now - last_dot >= 15.0:
                print(".", end="", flush=True)
                last_dot = now
            time.sleep(0.5)
    except BaseException:
        kill_pid_file(pid_file)
        ready_file.unlink(missing_ok=True)
        busy_file.unlink(missing_ok=True)
        req_file.unlink(missing_ok=True)
        raise

    resp = json.loads(resp_file.read_text())
    resp_file.unlink(missing_ok=True)
    if str(resp.get("id") or "") != {req_id!r}:
        kill_pid_file(pid_file)
        ready_file.unlink(missing_ok=True)
        raise RuntimeError(f"Colab RPC id mismatch: expected {req_id!r}, got {{resp.get('id')!r}}")
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "Colab worker batch error"))
    if not Path({out_zip!r}).is_file():
        raise RuntimeError(f"Colab worker returned ok but output zip missing: {out_zip!r}")

    # Handoff: if another project has a live lease, kill our worker so 100 % of T4 VRAM is freed.
    others = prune_other_leases()
    if others:
        kill_pid_file(pid_file)
        ready_file.unlink(missing_ok=True)
    write_json(state_file, {{
        "last_project": "{PROJECT_NAME}",
        "last_used_at": time.time(),
        "stopping": False,
    }})
    print("\\n" + json.dumps(resp["report"]), flush=True)
finally:
    lease_file.unlink(missing_ok=True)
    try:
        fcntl.flock(lf_fd.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    lf_fd.close()
"""


def _build_idle_stop_code(idle_seconds: int) -> str:
    return f"""
import fcntl, json, os, signal, time
from pathlib import Path

pool = Path("/content/pool")
managed = pool / "managed.json"
leases = pool / "leases"
state_file = pool / "state.json"
lock_file = pool / "gpu.lock"
pid_file = Path("/content/colorizer/worker.pid")
ready_file = Path("/content/colorizer/rpc/ready")


def kill_self_worker():
    if not pid_file.exists():
        return
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, signal.SIGTERM)
        for _ in range(25):
            try:
                os.kill(pid, 0)
                time.sleep(0.2)
            except OSError:
                break
    except Exception:
        pass
    pid_file.unlink(missing_ok=True)
    ready_file.unlink(missing_ok=True)


if not managed.exists():
    print(json.dumps({{"stop": False, "reason": "unmanaged"}}))
else:
    try:
        ok_marker = json.loads(managed.read_text()).get("managed_by") == {POOL_MARKER!r}
    except Exception:
        ok_marker = False
    if not ok_marker:
        print(json.dumps({{"stop": False, "reason": "unmanaged"}}))
    else:
        fd = open(lock_file, "a+")
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fd.close()
            print(json.dumps({{"stop": False, "reason": "busy"}}))
        else:
            try:
                # Always release our own idle worker VRAM when idle check fires.
                kill_self_worker()
                now = time.time()
                live = []
                if leases.exists():
                    for lf in leases.glob("*.json"):
                        try:
                            d = json.loads(lf.read_text())
                            if now - float(d.get("updated_at", 0)) > float(d.get("ttl_sec", {LEASE_TTL_SECONDS})):
                                lf.unlink(missing_ok=True)
                                continue
                            live.append(lf.stem)
                        except Exception:
                            lf.unlink(missing_ok=True)
                last_used = 0.0
                if state_file.exists():
                    try:
                        last_used = float(json.loads(state_file.read_text()).get("last_used_at", 0.0))
                    except Exception:
                        pass
                if live:
                    print(json.dumps({{"stop": False, "reason": "active_leases", "leases": live}}))
                elif now - last_used < {idle_seconds}:
                    print(json.dumps({{"stop": False, "reason": "recently_used"}}))
                else:
                    tmp = state_file.with_suffix(".tmp")
                    tmp.write_text(json.dumps({{
                        "last_project": "{PROJECT_NAME}",
                        "last_used_at": last_used,
                        "stopping": True,
                    }}))
                    os.replace(tmp, state_file)
                    print(json.dumps({{"stop": True}}))
            finally:
                try:
                    fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                fd.close()
"""


# ---- Batch packing / unpacking ----


def pack_batch_zip(
    pages: list[Image.Image],
    references: list[Image.Image],
    chain: list[Image.Image],
    skin: list[Image.Image],
    hints: list[Image.Image | None] | None,
    params,
    library_sets: tuple[str, ...],
) -> bytes:
    """Serialize one GPU batch into a single ZIP for transfer to Colab."""
    buf = io.BytesIO()
    hint_indices: list[int] = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for prefix, imgs in (("pages", pages), ("refs", references), ("chain", chain), ("skin", skin)):
            for i, img in enumerate(imgs):
                ib = io.BytesIO()
                img.convert("RGB").save(ib, "JPEG", quality=95, subsampling=0)
                zf.writestr(f"{prefix}/{i:03d}.jpg", ib.getvalue())
        if hints:
            for i, h in enumerate(hints):
                if h is not None:
                    hint_indices.append(i)
                    hb = io.BytesIO()
                    h.convert("RGBA").save(hb, "PNG", compress_level=1)
                    zf.writestr(f"hints/{i:03d}.png", hb.getvalue())
        meta = {
            "params": asdict(params),
            "library_sets": list(library_sets),
            "n_pages": len(pages),
            "n_refs": len(references),
            "n_chain": len(chain),
            "n_skin": len(skin),
            "hint_indices": hint_indices,
        }
        zf.writestr("meta.json", json.dumps(meta))
    return buf.getvalue()


def unpack_result_zip(data: bytes, expected_pages: int) -> tuple[list[Image.Image], dict]:
    """Read colored images and report from Colab's output ZIP."""
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        report = json.loads(zf.read("report.json"))
        images = []
        for i in range(expected_pages):
            with zf.open(f"{i:03d}.jpg") as f:
                images.append(Image.open(f).convert("RGB").copy())
    return images, report


def _parse_last_json(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise ColabError(f"Expected JSON output from Colab VM, got: {stdout[-300:]!r}")


class ColabGpuClient:
    """Runs Cobra batches on a shared Google Colab GPU VM per the Space-to-Space pool spec."""

    def __init__(
        self,
        token_json: str,
        gpu: str = "T4",
        idle_stop_seconds: int = 300,
        space_repo: str = DEFAULT_SPACE_REPO,
        space_id: str | None = None,
        api: ColabApi | None = None,
        jupyter_factory=JupyterClient,
        breaker: ColabRefusalBreaker | None = None,
    ) -> None:
        self._token_json = token_json.strip()
        self.gpu = gpu
        self.idle_stop_seconds = max(0, idle_stop_seconds)
        self.space_repo = space_repo
        self.space_id = space_id or os.environ.get("SPACE_ID") or DEFAULT_SPACE_REPO
        if breaker is None and api is None:
            breaker = ColabRefusalBreaker(use_env_gcs=True)
        elif breaker is None and api is not None:
            breaker = getattr(api, "_breaker", None)
        self.breaker = breaker
        self._api = api or (ColabApi(self._token_json, breaker=self.breaker) if self._token_json else None)
        self._jupyter_factory = jupyter_factory
        self._lock = threading.Lock()
        self._idle_timer: threading.Timer | None = None

    def available(self) -> bool:
        if self._api is None or not self._token_json:
            return False
        if self.breaker is not None and self.breaker.check() is not None:
            return False
        return True

    def _schedule_idle_reap(self) -> None:
        with self._lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
            delay = max(1, self.idle_stop_seconds) if self.idle_stop_seconds > 0 else 1
            t = threading.Timer(delay, self._idle_reap)
            t.daemon = True
            t.start()
            self._idle_timer = t

    def _attach_existing(
        self, assignment: ColabAssignment, allow_stopping: bool = False
    ) -> tuple[ColabAssignment, JupyterClient, str] | None:
        jc = self._jupyter_factory(assignment.url, assignment.token)
        kid = jc.create_kernel()
        try:
            info = _parse_last_json(jc.execute(kid, _build_check_managed_code(False, self.space_id)))
            if not info.get("managed"):
                time.sleep(10.0)
                info = _parse_last_json(jc.execute(kid, _build_check_managed_code(False, self.space_id)))
            if not info.get("managed"):
                raise ColabUnavailableError("Unmanaged/manual Colab GPU session is active")
            if info.get("stopping"):
                if allow_stopping:
                    jc.delete_kernel(kid)
                    return None
                raise ColabUnavailableError("Shared Colab VM is currently stopping")
            return assignment, jc, kid
        except Exception:
            jc.delete_kernel(kid)
            raise

    def _ensure_not_refused(self, force: bool = True) -> None:
        if self.breaker is None:
            return
        existing = self.breaker.check(force=force)
        if existing is not None:
            reason = existing.get("reason") or f"{REFUSED_KEY} present"
            raise ColabRefusedError(
                f"{COLAB_PAUSED_MESSAGE} ({reason})",
                status_code=existing.get("status_code"),
            )

    def _discover_or_assign(self) -> tuple[ColabAssignment, JupyterClient, str]:
        """Step 1 of the pool contract: find managed GPU VM or assign at most ONE (never touch manual VMs)."""
        assert self._api is not None
        self._ensure_not_refused(force=True)

        gpus = [a for a in self._api.list_assignments() if a.variant == 1]
        if gpus:
            attached = self._attach_existing(gpus[0], allow_stopping=True)
            if attached is not None:
                return attached
            time.sleep(10.0)
            gpus = [a for a in self._api.list_assignments() if a.variant == 1]
            if gpus:
                attached = self._attach_existing(gpus[0], allow_stopping=False)
                assert attached is not None
                return attached

        # Re-check shared refusal lock immediately before the single allowed assign() call.
        self._ensure_not_refused(force=True)
        try:
            assignment = self._api.assign(self.gpu)
        except TooManyAssignmentsError as exc:
            log.info("Colab HTTP 412 race during assign; sleeping 5s and checking list_assignments() once")
            time.sleep(5.0)
            gpus = [a for a in self._api.list_assignments() if a.variant == 1]
            if not gpus:
                raise ColabUnavailableError(
                    f"Colab HTTP 412 and no managed GPU VM found on re-check: {exc}"
                ) from exc
            attached = self._attach_existing(gpus[0], allow_stopping=False)
            assert attached is not None
            return attached

        jc = self._jupyter_factory(assignment.url, assignment.token)
        kid = jc.create_kernel()
        try:
            jc.execute(kid, _build_check_managed_code(True, self.space_id))
            return assignment, jc, kid
        except Exception:
            jc.delete_kernel(kid)
            raise

    def _colorize_once(self, in_bytes: bytes, n_pages: int) -> GpuResult:
        req_id = uuid.uuid4().hex[:10]
        in_rel = f"content/colorizer/in_{req_id}.zip"
        out_rel = f"content/colorizer/out_{req_id}.zip"

        assignment, jc, kid = self._discover_or_assign()
        try:
            jc.execute(kid, _build_bootstrap_code(self.space_repo, self.space_id), timeout=600.0)
            jc.upload_bytes(in_rel, in_bytes)
            stdout = jc.execute(
                kid,
                _build_run_turn_code(req_id, f"/{in_rel}", f"/{out_rel}", self.space_id),
                timeout=1200.0,
            )
            _parse_last_json(stdout)  # validates turn completed cleanly
            out_bytes = jc.download_bytes(out_rel)
            images, report = unpack_result_zip(out_bytes, n_pages)
            log.info(
                "Colab (%s) colored %d pages in %.1fs (peak %.1f GB VRAM)",
                report.get("gpu_name", assignment.accelerator),
                n_pages,
                report.get("colab_seconds", 0.0),
                report.get("peak_vram_gb", 0.0),
            )
            # gpu_seconds=0.0 so ZeroGPU's HubQuota._spent is never charged for Colab calls.
            return GpuResult(images=images, gpu_seconds=0.0, report=report)
        except ColabError as exc:
            if "POOL_STOPPING" in str(exc):
                raise ColabUnavailableError("Shared Colab VM is stopping; retrying shortly") from exc
            raise
        finally:
            jc.delete_file(f"content/pool/leases/{PROJECT_NAME}.json")
            jc.delete_file(in_rel)
            jc.delete_file(out_rel)
            jc.delete_kernel(kid)
            self._schedule_idle_reap()

    def colorize(
        self,
        pages: list[Image.Image],
        references: list[Image.Image],
        chain: list[Image.Image],
        options: JobOptions,
        skin: list[Image.Image] = (),
        hints: list[Image.Image | None] | None = None,
    ) -> GpuResult:
        self._ensure_not_refused(force=False)
        if not self.available():
            raise ColabUnavailableError("COLAB_OAUTH_TOKEN_JSON is not configured")
        from main.gpu import job_params

        params, library_sets = job_params(options, has_references=bool(references), has_skin=bool(skin))
        in_bytes = pack_batch_zip(list(pages), list(references), list(chain), list(skin), hints, params, library_sets)

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                return self._colorize_once(in_bytes, len(pages))
            except ColabUnavailableError:
                raise
            except (ColabError, requests.RequestException, zipfile.BadZipFile) as exc:
                last_exc = exc
                if attempt == 0:
                    log.warning("Colab batch failed (attempt 1, retrying once): %s", exc)
                    time.sleep(5.0)
                    continue
        # Convert persistent Colab transport/worker errors into ColabUnavailableError so the
        # worker pauses in WAITING_QUOTA instead of saving uncolored pages and marking DONE.
        raise ColabUnavailableError(f"Colab batch failed after retry: {last_exc}") from last_exc

    def _idle_reap(self) -> None:
        """Stop the managed Colab VM if no project has a live lease and idle timeout elapsed."""
        if not self.available() or self._api is None:
            return
        try:
            gpus = [a for a in self._api.list_assignments() if a.variant == 1]
            if not gpus:
                return
            assignment = gpus[0]
            jc = self._jupyter_factory(assignment.url, assignment.token)
            kid = jc.create_kernel()
            try:
                res = _parse_last_json(jc.execute(kid, _build_idle_stop_code(self.idle_stop_seconds), timeout=60.0))
            finally:
                jc.delete_kernel(kid)
            if res.get("stop"):
                self._api.unassign(assignment.endpoint)
                log.info("Stopped idle shared Colab VM (%s)", assignment.endpoint)
            else:
                log.debug("Kept shared Colab VM (%s): %s", assignment.endpoint, res.get("reason"))
        except Exception as exc:
            log.warning("Colab idle check failed: %s", exc)


class FallbackBudget:
    """Budget wrapper for `Worker`: passes through while ZeroGPU has quota, suppresses the
    reserve pause when Colab fallback is available, and ignores Colab calls (`gpu_seconds == 0`)."""

    def __init__(self, inner, colab: ColabGpuClient) -> None:
        self.inner = inner
        self.colab = colab

    @property
    def limit(self) -> float:
        return self.inner.limit

    def used(self, now: float | None = None) -> float:
        return self.inner.used(now)

    def refresh(self) -> None:
        self.inner.refresh()

    def save(self) -> None:
        self.inner.save()

    def record(self, gpu_seconds: float, now: float | None = None) -> None:
        if gpu_seconds > 0:
            self.inner.record(gpu_seconds, now)

    def wait_needed(self, next_call: float, now: float | None = None) -> float:
        wait = self.inner.wait_needed(next_call, now)
        if wait > 0 and self.colab.available():
            return 0.0
        return wait


class FallbackGpuClient:
    """Routes batches to ZeroGPU (`primary`) first, falling back to Colab when ZeroGPU hits
    its reserve or returns a quota error. Returns to ZeroGPU automatically after the daily reset."""

    def __init__(
        self,
        primary: GpuClient,
        quota,
        colab: ColabGpuClient,
        call_base_seconds: float = 8.0,
        call_page_seconds: float = 3.5,
    ) -> None:
        self.primary = primary
        self.quota = quota
        self.colab = colab
        self.call_base_seconds = call_base_seconds
        self.call_page_seconds = call_page_seconds

    def _call_colab(
        self,
        pages,
        references,
        chain,
        options,
        skin,
        hints,
        *,
        zerogpu_wait: float | None = None,
        reserve: bool = True,
    ) -> GpuResult:
        try:
            return self.colab.colorize(pages, references, chain, options, skin=skin, hints=hints)
        except ColabRefusedError as exc:
            est = self.call_base_seconds + len(pages) * self.call_page_seconds
            wait = self.quota.wait_needed(est)
            if wait <= 0 and zerogpu_wait:
                wait = zerogpu_wait
            if wait <= 0:
                wait = 3600.0
            log.warning("Colab refused allocation (%s); returning to ZeroGPU quota wait (%.0fs)", exc, wait)
            raise QuotaExceeded(
                f"{COLAB_PAUSED_MESSAGE} ({exc})",
                retry_after=wait,
                reserve=reserve,
                reason=COLAB_PAUSED_MESSAGE,
            ) from exc
        except ColabUnavailableError as exc:
            # Matches `jobs.quota_retry_after` ("No GPU was available" -> 300s pause, auto-retries).
            raise RuntimeError(f"No GPU was available (Colab fallback: {exc})") from exc

    def colorize(
        self,
        pages: list[Image.Image],
        references: list[Image.Image],
        chain: list[Image.Image],
        options: JobOptions,
        skin: list[Image.Image] = (),
        hints: list[Image.Image | None] | None = None,
    ) -> GpuResult:
        est = self.call_base_seconds + len(pages) * self.call_page_seconds
        wait = self.quota.wait_needed(est)
        if wait > 0 and self.colab.available():
            log.info("ZeroGPU quota at reserve; routing %d pages to Colab (%s)", len(pages), self.colab.gpu)
            return self._call_colab(
                pages, references, chain, options, skin, hints, zerogpu_wait=wait, reserve=True
            )
        try:
            return self.primary.colorize(pages, references, chain, options, skin=skin, hints=hints)
        except Exception as exc:
            primary_wait = quota_retry_after(str(exc))
            if primary_wait is not None and self.colab.available():
                log.info("ZeroGPU quota hit (%s); falling back to Colab (%s)", exc, self.colab.gpu)
                self.quota.refresh()
                return self._call_colab(
                    pages, references, chain, options, skin, hints, zerogpu_wait=primary_wait, reserve=False
                )
            raise


def breaker_from_settings(settings, storage: Storage | None = None) -> ColabRefusalBreaker:
    """Build a `ColabRefusalBreaker` backed by GCS bucket root when configured, else `work_dir`."""
    from main.storage import GCSStorage

    if isinstance(storage, GCSStorage):
        return ColabRefusalBreaker(storage=storage)
    creds_b64 = getattr(settings, "gcp_credentials_b64", "")
    bucket = getattr(settings, "gcp_bucket", "")
    if creds_b64 and bucket:
        return ColabRefusalBreaker(storage=GCSStorage(bucket, creds_b64))
    work_dir = getattr(settings, "work_dir", "/tmp/manga-colorizer")
    return ColabRefusalBreaker(work_dir=work_dir)


def wrap_for_fallback(
    primary: GpuClient,
    quota,
    settings,
    call_page_seconds: float = 3.5,
    storage: Storage | None = None,
    breaker: ColabRefusalBreaker | None = None,
) -> tuple[GpuClient, Any]:
    """Build `(gpu_client, worker_budget)` when `COLAB_FALLBACK=on`. Falls back cleanly to
    `(primary, quota)` if `COLAB_OAUTH_TOKEN_JSON` is missing or malformed."""
    token_json = os.environ.get("COLAB_OAUTH_TOKEN_JSON", "").strip()
    if not token_json:
        log.warning("COLAB_FALLBACK is on, but COLAB_OAUTH_TOKEN_JSON is not set; staying ZeroGPU-only")
        return primary, quota
    try:
        json.loads(token_json)
    except ValueError as exc:
        log.warning("COLAB_OAUTH_TOKEN_JSON is not valid JSON (%s); staying ZeroGPU-only", exc)
        return primary, quota
    active_breaker = breaker or breaker_from_settings(settings, storage=storage)
    colab = ColabGpuClient(
        token_json=token_json,
        gpu=settings.colab_gpu,
        idle_stop_seconds=settings.colab_idle_stop_seconds,
        space_repo=os.environ.get("SPACE_ID") or DEFAULT_SPACE_REPO,
        breaker=active_breaker,
    )
    log.info(
        "Colab fallback enabled (gpu=%s, idle_stop=%ds); ZeroGPU remains primary",
        settings.colab_gpu,
        settings.colab_idle_stop_seconds,
    )
    return (
        FallbackGpuClient(primary, quota, colab, settings.gpu_base_seconds, call_page_seconds),
        FallbackBudget(quota, colab),
    )

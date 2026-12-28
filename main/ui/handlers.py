"""Event handlers behind the Gradio page: login, uploads, job cards, preview and the Library tab.

`Handlers` gets the backend objects (`Services`, built in `main/app.py`) and keeps the
per-process UI caches (signed URLs, the bucket listing). Every handler checks the session token
on the server: the Space is public, so the page hiding things proves nothing.
"""

from __future__ import annotations

import hashlib
import html
import io
import logging
import math
import statistics
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
from gradio.data_classes import FileData, ListFiles
from PIL import Image

from main import auth
from main import storage as storage_mod
from main.archive import ArchiveError, page_names, read_page, read_pages
from main.config import settings
from main.jobs import (
    ACTIVE,
    DONE,
    DOWNLOAD_URL_TTL,
    PACKAGING,
    PREPARING,
    RUNNING,
    WAITING_QUOTA,
    Job,
    JobOptions,
    JobStore,
    LibraryItem,
    Worker,
)
from main.quota import HubQuota
from main.ui.render import (
    JobView,
    colab_refusal_banner,
    human_duration,
    job_list,
    library_list,
    recent_jobs,
    status_bar,
)

log = logging.getLogger("app")

STORAGE_FREE_TIER_BYTES = 5 * 1024**3  # GCS always-free: 5 GB-month (GCP's GB = 2^30 bytes)
SIGNED_OUT = "signed-out"  # BrowserState ignores empty values, so logging out stores this instead
PRESET_LABELS = {"Off": "off", "Subtle": "subtle", "Medium": "medium"}
DEFAULT_PAGE_SECONDS = 4.5  # wall time per page of a GPU call (GPU + CPU merge + upload), before measurements
LIBRARY_CACHE_SECONDS = 60  # one bucket listing per minute at most (GCS class A ops are metered)


class CallTimes:
    """Wall-clock finish time of each job's recent GPU calls; the worker records, the ETA reads."""

    def __init__(self, keep: int = 12) -> None:
        self.keep = keep
        self._times: dict[str, list[float]] = {}

    def record(self, job: Job) -> None:  # Worker's on_progress callback
        times = self._times.setdefault(job.id, [])
        times.append(time.time())
        del times[: -self.keep]

    def get(self, job_id: str) -> list[float]:
        return list(self._times.get(job_id, ()))


@dataclass
class Services:
    """The backend the frontend talks to (built once in main/app.py)."""

    storage: storage_mod.Storage
    store: JobStore
    worker: Worker
    quota: HubQuota
    quota_reserve_s: float
    call_times: CallTimes
    colab_breaker: Any = None


def validate_upload_name(name: str | None) -> str:
    """Validate an uploaded archive's original basename (`FileData.orig_name`).

    Missing metadata is rejected explicitly instead of falling back to Gradio's sanitized cache
    basename. Path separators, traversal segments, control characters and oversized names are
    rejected rather than stripped. Literal characters (including `%20`, brackets, spaces and
    unicode) are kept verbatim without decoding or inference.
    """
    if not isinstance(name, str) or not name or not name.strip():
        raise ValueError("Missing original filename metadata (orig_name).")
    return storage_mod.check_file_name(name)


def _escape_markdown(text: str) -> str:
    """Escape HTML and Markdown metacharacters so filenames render verbatim inside gr.Markdown."""
    escaped = html.escape(text, quote=True)
    for ch in ("\\", "*", "_", "[", "]", "`", "~", "(", ")"):
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


def keep_original_name(component: gr.File) -> gr.File:
    """Gradio strips characters like [ ] from uploaded files' paths; the browser still reports
    the real name in FileData.orig_name. Hand handlers `(path, orig_name)` pairs in input order,
    leaving `orig_name` raw (or `None` if missing) so handlers validate and reject missing
    metadata or unsafe paths explicitly instead of falling back to the sanitized cache basename."""
    base = component.preprocess

    def preprocess(payload):
        result = base(payload)
        if payload is None or result is None:
            return result
        if isinstance(payload, ListFiles):
            datas = [payload.root[0]] if component.file_count == "single" and payload.root else list(payload.root)
        else:
            datas = [payload]
        paths = result if isinstance(result, list) else [result]
        pairs: list[tuple[str, str | None]] = []
        for data, path in zip(datas, paths, strict=True):
            orig_name = data.orig_name if isinstance(data, FileData) else None
            pairs.append((str(path), orig_name))
        return pairs

    component.preprocess = preprocess
    return component


def _unchanged() -> tuple:
    """`gr.skip()` for job_action's outputs other than `selected` (fresh objects each call)."""
    return tuple(gr.skip() for _ in range(4))


def _authed(token: str | None) -> bool:
    return auth.verify_session(token)


def _client_id(request: gr.Request | None) -> str:
    if request is None:
        return "unknown"
    forwarded = request.headers.get("x-forwarded-for", "") if request.headers else ""
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _views(authed: bool, error: str = ""):
    return (
        gr.update(visible=not authed),
        gr.update(visible=authed),
        gr.Timer(active=authed),
        gr.update(value=error, visible=bool(error)),
    )


def _thumb(path: Path, width: int) -> Image.Image:
    img = Image.open(path)
    img.thumbnail((width, width * 2))
    return img.convert("RGB")


def _compare(ws: Path, colored: Path):
    names = page_names(ws / "source.zip")
    index = int(colored.stem)
    before = Image.open(io.BytesIO(read_page(ws / "source.zip", names[index - 1]))).convert("RGB")
    after = Image.open(colored).convert("RGB")
    before.thumbnail((1100, 1600))
    return before, after.resize(before.size, Image.LANCZOS)


def _worker_state(jobs: list[Job], colab_paused: bool = False) -> str:
    running = [j for j in jobs if j.status in (RUNNING, "preparing", "packaging")]
    if running:
        name = running[0].name
        return f"Colorizing {name[:28] + '…' if len(name) > 29 else name}"
    waiting = [j for j in jobs if j.status == WAITING_QUOTA and j.wait_until]
    if waiting:
        dur = human_duration(min(j.wait_until for j in waiting) - time.time())
        return f"Colab paused · quota wait ({dur})" if colab_paused else f"Paused for quota ({dur})"
    queued = sum(j.status == "queued" for j in jobs)
    if queued:
        return f"{queued} queued · Colab paused" if colab_paused else f"{queued} queued"
    return "Idle · Colab paused" if colab_paused else "Idle"


class Handlers:
    def __init__(self, services: Services) -> None:
        self.s = services
        self.limiter = auth.LoginLimiter()
        self._urls: dict[str, tuple[str, float]] = {}  # key -> (signed URL, expiry)
        self._url_lock = threading.Lock()
        self._library: tuple[float, list[LibraryItem]] | None = None

    # ------------------------------------------------------------ caches

    def _cached_url(self, key: str, sign) -> str | None:
        """Signed URLs are cached so the job list doesn't change (and re-render) every tick."""
        with self._url_lock:
            cached = self._urls.get(key)
            if cached and cached[1] - time.time() > 3600:
                return cached[0]
        try:
            url = sign()
        except Exception:  # storage hiccup: show the card without a link this time
            log.exception("Could not sign a download URL for %s", key)
            return None
        if url:
            with self._url_lock:
                self._urls[key] = (url, time.time() + 12 * 3600)
        return url

    def _download_url(self, job: Job) -> str | None:
        return self._cached_url(job.id, lambda: self.s.store.download_url(job.id))

    def _signed(self, key: str, name: str) -> str | None:
        """Signed download URL for a colored archive on the Library tab."""
        save_as = storage_mod.colored_name(name)
        return self._cached_url(key, lambda: self.s.storage.download_url(key, save_as, DOWNLOAD_URL_TTL))

    def _library_items(self, force: bool = False) -> list[LibraryItem]:
        if force or self._library is None or time.time() - self._library[0] > LIBRARY_CACHE_SECONDS:
            self._library = (time.time(), self.s.store.library())
        return self._library[1]

    def _storage_bytes(self) -> int | None:
        try:
            return self.s.storage.usage_bytes()
        except Exception:
            log.exception("Could not read bucket usage")
            return None

    # ------------------------------------------------------------ rendering

    def _eta(self, job: Job) -> float | None:
        if job.status != RUNNING or not job.to_color:
            return None
        times = self.s.call_times.get(job.id)
        intervals = [b - a for a, b in zip(times, times[1:], strict=False)]
        per_call = statistics.median(intervals) if intervals else DEFAULT_PAGE_SECONDS * settings.max_pages_per_call
        remaining_calls = math.ceil((job.to_color - job.done_pages) / settings.max_pages_per_call)
        return remaining_calls * per_call

    def _colab_refusal(self) -> dict | None:
        if self.s.colab_breaker is None:
            return None
        try:
            return self.s.colab_breaker.check()
        except Exception:
            log.exception("Could not check Colab refusal status")
            return None

    def _render(self, selected: str | None) -> tuple[str, str]:
        jobs = self.s.store.list()
        shown = recent_jobs(jobs)
        refusal = self._colab_refusal()
        colab_paused = refusal is not None
        views = [
            JobView(j, eta_seconds=self._eta(j),
                    download_url=self._download_url(j) if j.status == DONE or j.partial_pages else None,
                    selected=j.id == selected, colab_paused=colab_paused)
            for j in shown
        ]  # fmt: skip
        # Page polls only re-read the quota every 5 min; the worker refreshes it around jobs.
        stats = colab_refusal_banner(refusal) + status_bar(
            self.s.quota.snapshot(max_age=300), self.s.quota_reserve_s, self._storage_bytes(),
            STORAGE_FREE_TIER_BYTES, _worker_state(jobs, colab_paused=colab_paused),
        )  # fmt: skip
        return job_list(views, hidden=len(jobs) - len(shown)), stats

    def _ensure_local(self, job_id: str, name: str, status: str | None) -> Path:
        """Workspace with the source archive and colored pages (re-downloaded after a restart).
        `status` is None for an archive whose job record is gone (Library tab)."""
        ws = self.s.worker.workspace(job_id)
        pages_dir = ws / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        source = ws / "source.zip"
        if not source.exists():
            self.s.storage.download_file(self.s.store.layout.raw(job_id, name), source)
        if status in ACTIVE or any(pages_dir.iterdir()):
            return ws  # an active job's pages belong to the worker; it fills pages/ itself
        # Done, paused, failed or orphaned: unpack the colored pages from the stored archive. Never
        # wait for the job's lock: a resume may have just taken it for the whole run.
        lock = self.s.worker.job_lock(job_id)
        if not lock.acquire(blocking=False):
            return ws
        try:
            colored = ws / "colored.zip"
            self.s.storage.download_file(self.s.store.layout.colored(job_id, name), colored)
            originals = {e.index: e.data for e in read_pages(source)}
            for entry in read_pages(colored):
                if originals.get(entry.index) != entry.data:  # only pages that were colorized
                    (pages_dir / f"{entry.index:05d}{entry.ext}").write_bytes(entry.data)
            colored.unlink()
        finally:
            lock.release()
        return ws

    def _preview(self, job_id: str, name: str, status: str | None):
        try:
            ws = self._ensure_local(job_id, name, status)
        except Exception as exc:
            log.exception("Preview of %s failed", job_id)
            raise gr.Error(f"Couldn't load the preview: {exc}") from exc
        pages = sorted((ws / "pages").iterdir())
        names = page_names(ws / "source.zip")
        items = []
        for p in pages[:240]:
            index = int(p.stem)
            items.append((_thumb(p, 360), names[index - 1] if index <= len(names) else p.name))
        title = (
            f"<h2 class='mc-panel-title'>Preview</h2><p class='mc-panel-sub'>{html.escape(name)} · "
            f"{len(pages)} colored pages · click a page to compare it with the original</p>"
        )
        slider = _compare(ws, pages[0]) if pages else None
        return gr.update(visible=True), items, slider, title

    # ------------------------------------------------------------ session

    def restore(self, token: str | None):
        """Page load: a valid remembered session skips the password screen."""
        if not auth.configured():
            return (*_views(False, "The app password isn't configured (APP_PASSWORD secret)."), SIGNED_OUT)
        authed = _authed(token)
        return (*_views(authed), token if authed else SIGNED_OUT)

    def login(self, password: str, request: gr.Request):
        client = _client_id(request)
        wait = self.limiter.retry_after(client)
        if wait:
            return (*_views(False, f"Too many attempts. Try again in {human_duration(wait)}."), "", gr.skip())
        if not auth.configured():
            return (*_views(False, "The app password isn't configured (APP_PASSWORD secret)."), "", gr.skip())
        ok = auth.check_password(password or "")
        self.limiter.record(client, ok)
        if not ok:
            return (*_views(False, "Wrong password."), "", gr.skip())
        return (*_views(True), "", auth.issue_session())

    def logout(self):
        return (*_views(False), SIGNED_OUT, "")

    # ------------------------------------------------------------ jobs

    def refresh(self, token: str | None, selected: str | None, last_sig: str):
        if not _authed(token):
            return gr.skip(), gr.skip(), last_sig
        jobs_html, stats_html = self._render(selected)
        sig = hashlib.sha1((jobs_html + stats_html).encode()).hexdigest()
        if sig == last_sig:
            return gr.skip(), gr.skip(), last_sig  # unchanged: don't touch the DOM (no flicker)
        return jobs_html, stats_html, sig

    def describe_uploads(self, files, token: str | None):
        if not files or not _authed(token):
            return gr.update(value="", visible=False)
        lines = []
        quota = self.s.quota.snapshot(max_age=300)
        for idx, (path, raw_name) in enumerate(files, start=1):
            try:
                name = validate_upload_name(raw_name)
            except (ValueError, storage_mod.StorageError) as exc:
                has_name = isinstance(raw_name, str) and bool(raw_name.strip())
                label = _escape_markdown(raw_name) if has_name else f"Upload #{idx}"
                lines.append(f"**{label}** · {html.escape(str(exc))}")
                continue
            shown = _escape_markdown(name)
            try:
                n = len(page_names(Path(path)))
                calls = math.ceil(n / settings.max_pages_per_call)
                est = calls * (settings.max_pages_per_call * 2.9 + 1.5) / 60
                left = f" (of {quota.left_s / 60:.1f} min left today)" if quota else ""
                lines.append(f"**{shown}** · {n} pages · about {est:.1f} GPU min{left}")
            except (ArchiveError, zipfile.BadZipFile, OSError):
                lines.append(f"**{shown}** · not a readable ZIP/CBZ archive")
        return gr.update(value="\n\n".join(lines), visible=True)

    def start(self, files, preset_label: str, variety: bool, chain: bool, token: str | None):
        if not _authed(token):
            raise gr.Error("Your session expired. Reload the page and log in again.")
        if not files:
            raise gr.Error("Choose a ZIP or CBZ archive first.")
        options = JobOptions(color_preset=PRESET_LABELS.get(preset_label, "subtle"), background_variety=variety,
                             chain=chain)  # fmt: skip
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        problems: list[str] = []
        cleanup_paths: list[Path] = []
        try:
            for index, (path_str, raw_name) in enumerate(files):
                path = Path(path_str)
                cleanup_paths.append(path)
                try:
                    name = validate_upload_name(raw_name)
                    job = self.s.store.create(path, name, options)
                    entry: dict[str, Any] = {
                        "index": index,
                        "status": "accepted",
                        "name": job.name,
                        "download_name": storage_mod.colored_name(job.name),
                        "job_id": job.id,
                    }
                    accepted.append(entry)
                    results.append(entry)
                except (ArchiveError, ValueError, storage_mod.StorageError, OSError) as exc:
                    reason = str(exc)
                    reported_name = raw_name if isinstance(raw_name, str) and raw_name.strip() else None
                    entry = {
                        "index": index,
                        "status": "rejected",
                        "name": reported_name,
                        "reason": reason,
                    }
                    rejected.append(entry)
                    results.append(entry)
                    label = reported_name if reported_name is not None else f"Upload #{index + 1}"
                    problems.append(f"{label}: {reason}")
        finally:
            for path in dict.fromkeys(cleanup_paths):
                path.unlink(missing_ok=True)  # don't leave uploads in Gradio's cache
        for p in problems:
            gr.Warning(p)
        if accepted:
            gr.Info(f"Queued {len(accepted)} archive{'s' if len(accepted) > 1 else ''}. You can close this tab.")
        receipt = {
            "schema_version": 1,
            "accepted": accepted,
            "rejected": rejected,
            "results": results,
        }
        return None, gr.update(value="", visible=False), receipt

    def job_action(self, command: str, token: str | None, selected: str | None):
        """Buttons on job cards: '<action>:<job id>:<timestamp>' from the page script."""
        if not _authed(token):
            raise gr.Error("Your session expired. Reload the page and log in again.")
        try:
            action, job_id, _ = (command or "").split(":", 2)
        except ValueError:
            return gr.skip(), *_unchanged()
        closed = (None, gr.update(visible=False), [], None, "")  # the deleted job was being previewed
        if action == "library":  # refresh button on the Library tab
            self._library = None
            return selected, *_unchanged()
        if action == "libdel":  # Library tab: the job and its files, or orphaned files
            stored = next((i for i in self._library_items() if i.job_id == job_id), None)
            try:
                self.s.store.delete_stored(job_id)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            self._library = None
            gr.Info(f"Deleted {stored.name if stored else job_id}")
            return closed if selected == job_id else (selected, *_unchanged())
        if action == "libview":  # Library tab: any stored archive, with or without a job record
            stored = next((i for i in self._library_items() if i.job_id == job_id), None)
            if stored is None:
                gr.Warning("That archive is no longer in the bucket.")
                return selected, *_unchanged()
            job = self.s.store.get(job_id)
            return job_id, *self._preview(job_id, stored.name, job.status if job else None)
        if action == "quota":  # refresh button on the quota pill
            if self.s.quota.refresh() is None:
                gr.Warning("Couldn't read the GPU quota from Hugging Face right now.")
            return selected, *_unchanged()
        if action == "colab_reset":  # clear shared colab-pool/refused.json lock and resume Colab
            if self.s.colab_breaker is not None:
                self.s.colab_breaker.clear()
            resumed = self.s.store.resume_waiting_quota("Colab lock cleared; resuming")
            extra = f" Resumed {resumed} waiting job{'s' if resumed != 1 else ''}." if resumed else ""
            gr.Info(f"Colab lock cleared. Colab fallback resumed.{extra}")
            return selected, *_unchanged()
        job = self.s.store.get(job_id)
        if job is None:
            gr.Warning("That archive no longer exists.")
            return selected, *_unchanged()
        if action == "cancel":  # shown as "Pause"; Resume continues from the finished pages
            self.s.store.cancel(job_id)
            running = job.status in (PREPARING, RUNNING, PACKAGING)
            gr.Info("Pausing after the current batch of pages." if running else "Paused.")
        elif action == "partial":
            gr.Info("Building the archive with the pages colored so far…")
            try:
                job = self.s.worker.package_partial(job_id)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            self._library = None
            if job.status != DONE:
                gr.Info(
                    f"Ready: {job.partial_pages} of {job.to_color} pages colored, the rest kept as they were. "
                    "Use Download on the card."
                )
        elif action == "retry":
            self.s.store.retry(job_id)
            gr.Info("Resuming. Finished pages are kept.")
        elif action == "delete":
            try:
                self.s.store.delete(job_id)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            self._library = None
            gr.Info(f"Deleted {job.name}")
            if selected == job_id:
                return closed
        elif action == "preview":
            return job_id, *self._preview(job.id, job.name, job.status)
        return selected, *_unchanged()

    # ------------------------------------------------------------ preview and library

    def select_page(self, selected: str | None, token: str | None, evt: gr.SelectData):
        if not _authed(token) or not selected:
            return gr.skip()
        ws = self.s.worker.workspace(selected)
        pages = sorted((ws / "pages").iterdir()) if (ws / "pages").exists() else []
        if evt.index >= len(pages) or not (ws / "source.zip").exists():
            return gr.skip()
        return _compare(ws, pages[evt.index])

    def close_preview(self):
        return None, gr.update(visible=False), [], None

    def render_library(self, token: str | None, selected: str | None = None):
        if not _authed(token):
            return gr.skip()
        try:
            items = self._library_items()
        except Exception as exc:
            log.exception("Could not list the bucket")
            return f"<p class='mc-panel-sub'>Couldn't list the bucket: {html.escape(str(exc))}</p>"
        return library_list(items, {i.key: self._signed(i.key, i.name) for i in items}, selected=selected)

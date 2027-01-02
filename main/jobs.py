"""Archive jobs: state, persistence, and the background worker that colorizes them.

One worker thread processes one job at a time, one GPU call (`settings.max_pages_per_call`
pages) after another. Everything needed to resume lives in storage, so a Space restart, a
closed browser tab or a used-up daily quota never loses work:

    raw/<id>/<name>            the upload (source of truth for pages)
    jobs/<id>/job.json         status, options, counters; written on state changes
    jobs/<id>/chunks/<i>.zip   finished pages of the GPU call that started at page index i; on
                               resume, finished pages are skipped and only the rest is planned

Pages that are already in color (e.g. the cover) are kept byte for byte and become the
series references. Each call also gets the previous call's finished pages as a separate,
low-weight "chain" pool so the chapter's palette carries forward. The output archive has the
same name, entry names, order and non-image files as the upload.
"""

from __future__ import annotations

import contextvars
import inspect
import io
import logging
import os
import re
import secrets
import shutil
import threading
import time
import traceback
import zipfile
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol

import numpy as np
from PIL import Image

from main.archive import ArchiveError, PageEntry, read_pages
from main.colorizer.postprocess import (
    BOOTSTRAP_COOL_MIN_SHARE,
    DEFAULT_PRESET,
    PRESETS,
    guard_cool_colors,
    guard_hinted_skin,
    reference_palette,
    restore_original_detail,
)
from main.colorizer.skin_hints import cpu_threads, reuse_heads, reuse_labels
from main.references import filter_reference_pages, is_color_page, pick_bootstrap_references
from main.storage import Layout, Storage, check_file_name, colored_name, read_json, write_json

if TYPE_CHECKING:
    from main.colorizer.skin_hints import SkinColor

log = logging.getLogger(__name__)

ARCHIVE_EXTS = {".zip", ".cbz"}
COLOR_PAGE_THRESHOLD = 0.02  # share of clearly colored pixels (main/references.py)
MAX_SERIES_REFERENCES = 8  # colored pages used as references (more costs embedding time)
MAX_SKIN_REFERENCES = 8  # skin reference pages read from storage (embedded once per Space start)
SKIN_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
CHAIN_PAGES = 4  # with `chain` on: the last finished pages before a call (what the chain tests measured)
DOWNLOAD_URL_TTL = timedelta(hours=12)

QUEUED, PREPARING, RUNNING, WAITING_QUOTA, PACKAGING = "queued", "preparing", "running", "waiting_quota", "packaging"
DONE, FAILED, CANCELLED = "done", "failed", "cancelled"  # CANCELLED is shown as "Paused" (Resume continues)
ACTIVE = {QUEUED, PREPARING, RUNNING, WAITING_QUOTA, PACKAGING}
FINAL = {DONE, FAILED, CANCELLED}
PARTIAL_OK = {CANCELLED, FAILED, WAITING_QUOTA}  # states where "download so far" can be built
PAUSED_MESSAGE = "Paused. Resume continues from the finished pages"


@dataclass
class JobOptions:
    color_preset: str = DEFAULT_PRESET
    background_variety: bool = False  # generic scene library; off: fewer stray colors, 3 patches per quadrant not 4
    chain: bool = False  # previous call's pages as a low-weight pool (off: not clearly better, +0.4 s/page)
    steps: int = 10
    style: str = "shadow"
    palette_guard: bool = True  # tone down green/cyan/blue on characters that the colored pages don't have
    skin_hints: bool = True  # color hints on bare skin (main/colorizer/skin_hints.py; CPU only)
    hair_fix: bool = True  # hair back to its character's usual color after the job (main/colorizer/hair.py; CPU)
    clothes_fix: bool = True  # garments back to their cover colors after the job (main/colorizer/clothes.py; CPU)


@dataclass
class Job:
    id: str
    name: str  # original upload name, exactly as the user's file was called
    size_bytes: int
    created: float
    options: JobOptions = field(default_factory=JobOptions)
    status: str = QUEUED
    message: str = "Waiting to start"
    updated: float = 0.0
    total_pages: int = 0  # image pages in the archive
    color_pages: int = 0  # kept as-is and used as references
    to_color: int = 0  # grayscale pages to colorize
    done_pages: int = 0  # grayscale pages finished
    failed_pages: list[str] = field(default_factory=list)  # entry names kept uncolored after errors
    chunks_total: int = 0
    gpu_seconds: float = 0.0
    started: float | None = None
    finished: float | None = None
    wait_until: float | None = None  # when status == waiting_quota
    error: str | None = None
    output_size: int | None = None
    # Grayscale pages colored in the stored archive while the job isn't done ("download so far").
    partial_pages: int | None = None

    @property
    def progress(self) -> float:
        if self.status == DONE:
            return 1.0
        return self.done_pages / self.to_color if self.to_color else 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Job:
        data = dict(data)
        data["options"] = JobOptions(**data.get("options", {}))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


class QuotaExceeded(RuntimeError):
    """`reserve`: our own guard stopped before the quota ran out (vs. ZeroGPU refusing a call)."""

    def __init__(self, message: str, retry_after: float, reserve: bool = False, reason: str | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.reserve = reserve
        self.reason = reason


class GpuCallError(RuntimeError):
    """Raised when a GPU batch fails all retries; stops the job and pauses queued jobs instead
    of saving uncolored pages into checkpoints or marking an uncolored archive done."""


@dataclass
class GpuResult:
    images: list[Image.Image]  # raw model output per page, in input order
    gpu_seconds: float
    report: dict = field(default_factory=dict)


@dataclass
class _PreparedChunk:
    entries: list[PageEntry]
    sources: list[Image.Image]
    hints: list[Image.Image | None] | None


class _CpuWorker:
    """Single background CPU thread: high-priority tasks (chunk prep/finish) always run before
    low-priority idle tasks (hair/clothes prefetch), one unit at a time so ONNX sessions never
    contend for CPU cores and prefetch never delays the next GPU call."""

    def __init__(self) -> None:
        self._ctx = contextvars.copy_context()
        self._cond = threading.Condition()
        self._high: deque[tuple[Future, Callable, tuple]] = deque()
        self._idle: deque[Callable[[], None]] = deque()
        self._stop_idle = False
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="colorize-cpu", daemon=True)

    def __enter__(self) -> _CpuWorker:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        with self._cond:
            self._stop_idle = True
            self._closing = True
            self._cond.notify_all()
        self._thread.join()

    def submit(self, fn: Callable, *args) -> Future:
        fut: Future = Future()
        with self._cond:
            self._high.append((fut, fn, args))
            self._cond.notify()
        return fut

    def add_idle(self, fn: Callable[[], None]) -> None:
        with self._cond:
            if not self._stop_idle:
                self._idle.append(fn)
                self._cond.notify()

    def stop_idle(self) -> None:
        with self._cond:
            self._stop_idle = True
            self._idle.clear()
            self._cond.notify_all()

    def _run(self) -> None:
        self._ctx.run(self._loop)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._high and (self._stop_idle or not self._idle) and not self._closing:
                    self._cond.wait()
                if self._high:
                    fut, fn, args = self._high.popleft()
                    idle_fn = None
                elif not self._stop_idle and self._idle:
                    fut = None
                    idle_fn = self._idle.popleft()
                else:
                    return
            if fut is not None:
                if not fut.set_running_or_notify_cancel():
                    continue
                try:
                    fut.set_result(fn(*args))
                except BaseException as exc:
                    fut.set_exception(exc)
            else:
                try:
                    idle_fn()
                except Exception:
                    log.exception("Background CPU prefetch task failed")


class GpuClient(Protocol):
    def colorize(
        self,
        pages: list[Image.Image],
        references: list[Image.Image],
        chain: list[Image.Image],
        options: JobOptions,
        skin: list[Image.Image] = (),
        hints: list[Image.Image | None] | None = None,
    ) -> GpuResult: ...


class SkinHinter(Protocol):
    """`main.colorizer.skin_hints.SkinHinter`: CPU models, never raises."""

    def skin_color(self, references: list[Image.Image]) -> SkinColor: ...

    def hint(self, page: Image.Image, color: SkinColor) -> Image.Image | None: ...


class HairFixer(Protocol):
    """`main.colorizer.hair.HairFixer`: CPU models, never raises; returns only the pages it changed."""

    def fix(
        self,
        pages: list[int],
        gray: Callable[[int], Image.Image],
        colored: Callable[[int], Image.Image],
        references: list[Image.Image],
        hair: bool = True,
        clothes: bool = True,
    ) -> dict[int, Image.Image]: ...


_WAIT_RE = re.compile(r"[Tt]ry again in (?:(\d+) days?, )?(\d+):(\d{2}):(\d{2})")


def quota_retry_after(message: str) -> float | None:
    """Seconds to wait if `message` is a ZeroGPU quota/capacity error, else None."""
    if "quota" in message.lower() and "exceeded" in message.lower():
        m = _WAIT_RE.search(message)
        if m:
            days, h, mnt, s = (int(x) if x else 0 for x in m.groups())
            return days * 86400 + h * 3600 + mnt * 60 + s + 30
        return 3600.0
    if "GPU limit" in message or "No GPU was available" in message or "runs limit" in message:
        return 300.0
    return None


@dataclass
class LibraryItem:
    job_id: str
    name: str
    key: str
    size: int
    created: float
    job_status: str | None  # None: no job record (only the files are left)


JOB_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def new_job_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)


OUTPUT_QUALITIES = (95, 93, 91, 89)  # highest that keeps a page within its source's size


def output_name(name: str, ext: str) -> str:
    """Archive entry name for a page re-encoded as `ext` (same folder and stem)."""
    p = PurePosixPath(name)
    return name if p.suffix.lower() == ext else str(p.with_suffix(ext))


def encode_page(image: Image.Image, source: PageEntry, taken: set[str] = frozenset()) -> tuple[bytes, str]:
    """Encode a finished page about as small as its source page, without visible loss.
    Returns (bytes, extension).

    Colored PNGs come out ~3x the size of the grayscale originals (72 MB from a 22 MB
    archive), so lossless sources become JPEG: quality 95 with 4:2:0 chroma measured 0.97x
    the source size at 44 dB PSNR against the PNG (archive 273529, 54 pages). Chroma comes
    from a ~1 MP model output anyway, so subsampling it loses nothing real; the line art is
    in luma, which stays full resolution. JPEG and WebP sources keep their format. Quality
    steps down (not below 89) only while the page is still larger than its source. A PNG
    stays PNG only if `<stem>.jpg` is already taken by another entry.
    """
    rgb = image.convert("RGB")
    if source.ext == ".webp":
        fmt, ext = "WEBP", ".webp"
    elif source.ext in (".jpg", ".jpeg"):
        fmt, ext = "JPEG", source.ext
    elif output_name(source.name, ".jpg") in taken:
        buf = io.BytesIO()
        image.save(buf, "PNG", compress_level=6)
        return buf.getvalue(), source.ext
    else:
        fmt, ext = "JPEG", ".jpg"
    data = b""
    for quality in OUTPUT_QUALITIES:
        buf = io.BytesIO()
        if fmt == "JPEG":
            rgb.save(buf, "JPEG", quality=quality, subsampling=2, optimize=True)
        else:
            rgb.save(buf, "WEBP", quality=quality, method=4)
        data = buf.getvalue()
        if len(data) <= len(source.data):
            break
    return data, ext


def plan_chunks(gray_indices: list[int], size: int) -> list[list[int]]:
    return [gray_indices[i : i + size] for i in range(0, len(gray_indices), size)]


def pick_references(color_indices: list[int], limit: int = MAX_SERIES_REFERENCES) -> list[int]:
    """Up to `limit` colored pages, spread over the archive (covers + inserts)."""
    if len(color_indices) <= limit:
        return list(color_indices)
    step = len(color_indices) / limit
    return [color_indices[int(i * step)] for i in range(limit)]


class JobStore:
    """In-memory job table backed by storage. All methods are thread safe."""

    def __init__(self, storage: Storage) -> None:
        self.storage = storage
        self.layout = Layout(storage.prefix)
        self._jobs: dict[str, Job] = {}
        self._reserved: set[str] = set()
        self._lock = threading.RLock()
        self._cancel: set[str] = set()
        self.wakeup = threading.Event()

    def load(self) -> None:
        keys = [k for k in self.storage.list(self.layout.jobs_root()) if k.endswith("/job.json")]
        loaded = {}
        for key in keys:
            data = read_json(self.storage, key)
            if data:
                job = Job.from_dict(data)
                if job.status in {PREPARING, RUNNING, PACKAGING}:
                    job.status, job.message = QUEUED, "Resuming after a restart"
                loaded[job.id] = job
        with self._lock:
            self._jobs = loaded
        log.info("Loaded %d jobs from storage", len(loaded))

    def list(self) -> list[Job]:
        with self._lock:
            return sorted((Job.from_dict(j.to_dict()) for j in self._jobs.values()), key=lambda j: -j.created)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return Job.from_dict(job.to_dict()) if job else None

    def update(self, job_id: str, persist: bool = False, **changes) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            for k, v in changes.items():
                setattr(job, k, v)
            job.updated = time.time()
            snapshot = Job.from_dict(job.to_dict())
        if persist:
            write_json(self.storage, self.layout.job(job_id), snapshot.to_dict())
        return snapshot

    def create(self, upload: Path, name: str, options: JobOptions) -> Job:
        """Validate the upload, store it, and queue a job for it."""
        check_file_name(name)
        if PurePosixPath(name).suffix.lower() not in ARCHIVE_EXTS:
            raise ValueError("Upload a .zip or .cbz archive.")
        if not zipfile.is_zipfile(upload):
            raise ValueError(f"{name} is not a valid ZIP/CBZ archive.")
        if options.color_preset not in PRESETS:
            raise ValueError(f"Unknown color preset {options.color_preset!r}.")
        pages = read_pages(upload)  # raises ArchiveError for unsafe or oversized archives
        if not pages:
            raise ValueError("No images (.png, .jpg, .jpeg, .webp) found in the archive.")
        with self._lock:
            job_id = new_job_id()
            while job_id in self._jobs or job_id in self._reserved:
                job_id = new_job_id()
            self._reserved.add(job_id)
        try:
            job = Job(id=job_id, name=name, size_bytes=upload.stat().st_size, created=time.time(), options=options)
            job.total_pages = len(pages)
            job.updated = job.created
            self.storage.upload_file(self.layout.raw(job.id, name), upload, "application/zip")
            write_json(self.storage, self.layout.job(job.id), job.to_dict())
            with self._lock:
                self._jobs[job.id] = job
        finally:
            with self._lock:
                self._reserved.discard(job_id)
        self.wakeup.set()
        return Job.from_dict(job.to_dict())

    def cancel(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status in FINAL:
                return
            self._cancel.add(job_id)
            if job.status in {QUEUED, WAITING_QUOTA}:
                self._cancel.discard(job_id)
                self.update(job_id, persist=True, status=CANCELLED, message=PAUSED_MESSAGE, wait_until=None)

    def cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancel

    def clear_cancel(self, job_id: str) -> None:
        with self._lock:
            self._cancel.discard(job_id)

    def retry(self, job_id: str) -> None:
        """Re-queue a failed/cancelled job; finished GPU calls are kept and skipped."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status not in {FAILED, CANCELLED}:
                return
        self.update(job_id, persist=True, status=QUEUED, message="Queued again", error=None, finished=None)
        self.wakeup.set()

    def resume_waiting_quota(self, message: str = "Resuming") -> int:
        """Re-queue all jobs waiting on quota (e.g. after clearing a Colab refusal lock)."""
        with self._lock:
            ids = [j.id for j in self._jobs.values() if j.status == WAITING_QUOTA]
        for job_id in ids:
            self.update(job_id, persist=True, status=QUEUED, wait_until=None, message=message)
        if ids:
            self.wakeup.set()
        return len(ids)

    def pause_queued(self, message: str) -> int:
        """Pause all queued jobs so the worker stops after a GPU call error until checked."""
        with self._lock:
            ids = [j.id for j in self._jobs.values() if j.status == QUEUED]
        for job_id in ids:
            self.update(job_id, persist=True, status=CANCELLED, wait_until=None, message=message)
        return len(ids)

    def delete(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            if job.status in ACTIVE - {QUEUED, WAITING_QUOTA}:
                raise ValueError("Cancel the job before deleting it.")
            del self._jobs[job_id]
        for prefix in self.layout.job_prefixes(job_id):
            self.storage.delete_prefix(prefix)

    def library(self) -> list[LibraryItem]:
        """Every colored archive actually in storage (one listing), newest first. Includes
        archives whose job record is gone, so nothing in the bucket is invisible."""
        items = []
        for obj in self.storage.list_objects(f"{self.layout.prefix}/colored/"):
            parts = obj.key.split("/")
            if len(parts) < 3 or not JOB_ID_RE.match(parts[-2]):
                continue
            job = self.get(parts[-2])
            items.append(LibraryItem(parts[-2], parts[-1], obj.key, obj.size, obj.created, job.status if job else None))
        return sorted(items, key=lambda i: -i.created)

    def delete_stored(self, job_id: str) -> None:
        """Delete a job and all its files, or just the files if the job record is gone."""
        if not JOB_ID_RE.match(job_id):
            raise ValueError("Not a job id.")
        if self.get(job_id):
            self.delete(job_id)
            return
        for prefix in self.layout.job_prefixes(job_id):
            self.storage.delete_prefix(prefix)

    def download_url(self, job_id: str) -> str | None:
        """The finished archive, or the "so far" one while the job isn't done."""
        job = self.get(job_id)
        if not job or not (job.status == DONE or job.partial_pages):
            return None
        return self.storage.download_url(
            self.layout.colored(job.id, job.name), colored_name(job.name), DOWNLOAD_URL_TTL
        )

    def next_runnable(self, now: float | None = None) -> Job | None:
        now = time.time() if now is None else now
        with self._lock:
            ready = [
                j
                for j in self._jobs.values()
                if j.status == QUEUED or (j.status == WAITING_QUOTA and (j.wait_until or 0) <= now)
            ]
            return Job.from_dict(min(ready, key=lambda j: j.created).to_dict()) if ready else None

    def next_wakeup(self) -> float | None:
        with self._lock:
            waits = [j.wait_until for j in self._jobs.values() if j.status == WAITING_QUOTA and j.wait_until]
            return min(waits) if waits else None


class Cancelled(Exception):
    pass


class Budget:
    """Our own guard on daily GPU use, on top of ZeroGPU's quota errors (which are the ground
    truth). Rolling 24 h window of measured GPU-function seconds, padded per call because the
    quota also counts startup and transfer time. Persisted so restarts keep counting."""

    WINDOW = 86400.0

    def __init__(self, storage: Storage, limit_seconds: float, per_call_overhead: float = 2.0) -> None:
        self.storage = storage
        self.key = f"{storage.prefix}/usage.json"
        self.limit = limit_seconds
        self.overhead = per_call_overhead
        self._lock = threading.Lock()
        data = read_json(storage, self.key) or {}
        self._calls: list[tuple[float, float]] = [tuple(c) for c in data.get("calls", [])]

    def _prune(self, now: float) -> None:
        self._calls = [c for c in self._calls if now - c[0] < self.WINDOW]

    def used(self, now: float | None = None) -> float:
        now = time.time() if now is None else now
        with self._lock:
            self._prune(now)
            return sum(s for _, s in self._calls)

    def record(self, gpu_seconds: float, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            self._calls.append((now, round(gpu_seconds + self.overhead, 1)))
            self._prune(now)

    def save(self) -> None:
        with self._lock:
            data = {"calls": list(self._calls)}
        write_json(self.storage, self.key, data)

    def refresh(self) -> None:
        """Interface parity with `main.quota.HubQuota` (nothing to re-read here)."""

    def wait_needed(self, next_call: float, now: float | None = None) -> float:
        """Seconds until `next_call` more seconds fit under the limit (0 = go ahead)."""
        now = time.time() if now is None else now
        with self._lock:
            self._prune(now)
            total = sum(s for _, s in self._calls)
            if total + next_call <= self.limit:
                return 0.0
            for ts, s in self._calls:  # oldest first: when enough has aged out of the window
                total -= s
                if total + next_call <= self.limit:
                    return ts + self.WINDOW - now + 1
            return self.WINDOW


class Worker:
    """Background thread: runs queued jobs one GPU call at a time."""

    def __init__(
        self,
        store: JobStore,
        gpu: GpuClient,
        work_dir: Path,
        chunk_size: int = 4,
        on_progress: Callable[[Job], None] | None = None,
        budget: Budget | None = None,
        call_base_seconds: float = 8.0,
        call_page_seconds: float = 3.0,
        character_mask: Callable[[Image.Image], np.ndarray] | None = None,
        skin_hinter: SkinHinter | None = None,
        hair_fixer: HairFixer | None = None,
    ) -> None:
        self.budget = budget
        # booru_yolo + AnimeSeg on the CPU, for skin color hints; None turns them off.
        self.skin_hinter = skin_hinter
        # Head detector + AnimeSeg + CCIP on the CPU, for the hair fix after a job; None turns it off.
        self.hair_fixer = hair_fixer
        # anime-seg on the CPU, for the palette guard; None turns the guard off.
        self.character_mask = character_mask
        # Quota check before each call: base + pages * per-page, sized to that call (the last one is often short).
        self.call_base_seconds = call_base_seconds
        self.call_page_seconds = call_page_seconds
        self.store = store
        self.gpu = gpu
        self.work_dir = Path(work_dir)
        self.chunk_size = chunk_size
        self.on_progress = on_progress
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._job_locks: dict[str, threading.Lock] = {}
        self._job_locks_guard = threading.Lock()

    # ---- lifecycle ----

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="colorize-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.store.wakeup.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self.store.next_runnable()
            if job is None:
                wake = self.store.next_wakeup()
                timeout = 60.0 if wake is None else max(1.0, min(60.0, wake - time.time()))
                self.store.wakeup.wait(timeout)
                self.store.wakeup.clear()
                continue
            self.run_job(job.id)
            self.cleanup()

    # ---- one job ----

    def call_estimate(self, pages: int) -> float:
        """Charged GPU seconds to expect from one call of `pages` pages (deliberately on the high side)."""
        return self.call_base_seconds + pages * self.call_page_seconds

    def workspace(self, job_id: str) -> Path:
        return self.work_dir / job_id

    def job_lock(self, job_id: str) -> threading.Lock:
        """One job's workspace is used by one thread at a time (the worker or a "download so far")."""
        with self._job_locks_guard:
            return self._job_locks.setdefault(job_id, threading.Lock())

    def run_job(self, job_id: str) -> None:
        with self.job_lock(job_id):
            self._run_job(job_id)

    def _run_job(self, job_id: str) -> None:
        try:
            job = self.store.get(job_id)
            fixes = job.options.hair_fix or job.options.clothes_fix
            reuse = self.skin_hinter and self.hair_fixer and job.options.skin_hints and fixes
            with (reuse_labels() if reuse else nullcontext()), (reuse_heads() if reuse else nullcontext()):
                self._run(job_id)
        except Cancelled:
            self.store.clear_cancel(job_id)
            self.store.update(job_id, persist=True, status=CANCELLED, message=PAUSED_MESSAGE)
        except QuotaExceeded as exc:
            until = time.time() + exc.retry_after
            local = time.strftime("%H:%M UTC", time.gmtime(until))
            reason = exc.reason or (
                "Kept today's last GPU minutes in reserve" if exc.reserve else "Daily GPU quota used up"
            )
            self.store.update(
                job_id,
                persist=True,
                status=WAITING_QUOTA,
                wait_until=until,
                message=f"{reason}; continues automatically at {local}",
            )
        except GpuCallError as exc:
            log.error("Job %s stopped after GPU call error: %s", job_id, exc)
            self.store.update(
                job_id,
                persist=True,
                status=FAILED,
                error=str(exc)[:500],
                message="Stopped after GPU error (see details); Resume continues from the last finished pages",
                finished=time.time(),
            )
            paused = self.store.pause_queued(
                "Paused after a GPU error on another archive; Resume once checked"
            )
            if paused:
                log.warning("Paused %d queued job(s) after GPU call error on %s", paused, job_id)
        except (ArchiveError, ValueError) as exc:
            self.store.update(
                job_id, persist=True, status=FAILED, error=str(exc), message=str(exc), finished=time.time()
            )
        except Exception as exc:  # unexpected: keep the trace in logs, a short reason in the UI
            log.error("Job %s failed:\n%s", job_id, traceback.format_exc())
            self.store.update(
                job_id,
                persist=True,
                status=FAILED,
                error=f"{type(exc).__name__}: {exc}"[:500],
                message="Failed (see details); Retry continues from the last finished pages",
                finished=time.time(),
            )

    def _check_cancel(self, job_id: str) -> None:
        if self.store.cancel_requested(job_id):
            raise Cancelled

    def _run(self, job_id: str) -> None:
        store, layout = self.store, self.store.layout
        job = store.update(job_id, persist=True, status=PREPARING, message="Preparing pages", wait_until=None)
        if self.budget:
            self.budget.refresh()  # fresh quota numbers before the first GPU call
        ws = self.workspace(job_id)
        (ws / "pages").mkdir(parents=True, exist_ok=True)
        source = ws / "source.zip"
        if not source.exists():
            store.storage.download_file(layout.raw(job.id, job.name), source)
        pages = read_pages(source)
        by_index = {p.index: p for p in pages}
        taken = {p.name for p in pages}
        color = [p.index for p in pages if is_color_page(p.open(), COLOR_PAGE_THRESHOLD)]
        gray = [i for i in by_index if i not in set(color)]
        if not gray:
            raise ValueError("Every page is already in color; nothing to colorize.")
        # Plan over the pages not finished yet, so checkpoints stay valid if the call size changes.
        finished = self._restore_checkpoints(job) & set(gray)
        chunks = plan_chunks([i for i in gray if i not in finished], self.chunk_size)
        job = store.update(
            job_id, total_pages=len(pages), color_pages=len(color), to_color=len(gray), chunks_total=len(chunks)
        )
        ref_color = filter_reference_pages([(i, by_index[i].open()) for i in color])
        if len(ref_color) < len(color):
            log.info(
                "Job %s: skipped %d non-art/tinted color page(s) as references (%d full-color kept)",
                job_id,
                len(color) - len(ref_color),
                len(ref_color),
            )
        references = [by_index[i].open().convert("RGB") for i in pick_references(ref_color)]
        bootstrapped: list[Image.Image] = []
        bootstrapped_done = bool(ref_color)
        if not ref_color and finished:
            bootstrapped = self._bootstrap_references(job, gray)
            if bootstrapped:
                references = bootstrapped
                bootstrapped_done = True
                log.info(
                    "Job %s: restored %d chunk-0 bootstrap reference(s) for 0-cover archive",
                    job_id,
                    len(references),
                )
        skin = self._skin_references()
        palette = (
            reference_palette(references, cool_min_share=BOOTSTRAP_COOL_MIN_SHARE)
            if self.character_mask and job.options.palette_guard and not ref_color
            else (reference_palette(references) if self.character_mask and job.options.palette_guard else None)
        )
        hinter = self.skin_hinter if job.options.skin_hints else None
        skin_color = hinter.skin_color(references if ref_color else []) if hinter else None
        dark_tones: list[float] = []
        finished_pages = len(finished)
        job = store.update(
            job_id,
            persist=True,
            status=RUNNING,
            started=job.started or time.time(),
            done_pages=finished_pages,
            message="Colorizing",
        )

        enhance = PRESETS[job.options.color_preset]
        log.info(
            "Job %s: %d pages in %d calls (cpu_threads=%d, os_cpu=%s)",
            job_id,
            len(gray),
            len(chunks),
            cpu_threads(),
            os.cpu_count(),
        )
        t_chunks = time.perf_counter()
        gpu_wait, prep_wait, finish_wait = 0.0, 0.0, 0.0
        stop_prep = threading.Event()

        def stop_check() -> bool:
            return stop_prep.is_set() or self.store.cancel_requested(job_id)

        state = {"done": finished_pages, "gpu": job.gpu_seconds, "failed": list(job.failed_pages)}
        pending_finish: Future[None] | None = None
        next_prep: Future[_PreparedChunk | None] | None = None

        def drain_finish() -> None:
            nonlocal pending_finish, finish_wait
            if pending_finish is not None:
                t = time.perf_counter()
                try:
                    pending_finish.result()
                finally:
                    pending_finish = None
                    finish_wait += time.perf_counter() - t

        hair_active = (
            self.hair_fixer is not None and (job.options.hair_fix or job.options.clothes_fix) and bool(ref_color)
        )
        hair_prefetch = (
            self.hair_fixer.start_prefetch(clothes=job.options.clothes_fix)
            if chunks and hair_active and hasattr(self.hair_fixer, "start_prefetch")
            else None
        )

        # Overlap CPU work (previous chunk's postprocess/upload, next chunk's skin hints, and
        # lower-priority hair/clothes head+CCIP prefetch) with GPU calls on one background thread
        # so CPU tasks don't fight over cores and prefetch never delays the next GPU call.
        with _CpuWorker() as cpu:
            try:
                for n, chunk in enumerate(chunks):
                    if self.store.cancel_requested(job_id):
                        stop_prep.set()
                        cpu.stop_idle()
                        drain_finish()
                        raise Cancelled
                    if self.budget:
                        wait = self.budget.wait_needed(self.call_estimate(len(chunk)))
                        if wait:
                            stop_prep.set()
                            cpu.stop_idle()
                            drain_finish()
                            self.budget.save()
                            raise QuotaExceeded("Daily GPU budget reached", wait, reserve=True)

                    t = time.perf_counter()
                    if next_prep is not None:
                        prepared = next_prep.result()
                        next_prep = None
                    else:
                        prepared = self._prepare_chunk(
                            [by_index[i] for i in chunk], skin_color, stop_check, dark_tones
                        )
                    prep_wait += time.perf_counter() - t
                    if prepared is None:
                        stop_prep.set()
                        cpu.stop_idle()
                        drain_finish()
                        raise Cancelled

                    if not bootstrapped_done and n > 0:
                        drain_finish()
                        bootstrapped = self._bootstrap_references(job, gray)
                        bootstrapped_done = True
                        if bootstrapped:
                            references = bootstrapped
                            if self.character_mask and job.options.palette_guard:
                                palette = reference_palette(references, cool_min_share=BOOTSTRAP_COOL_MIN_SHARE)
                            log.info(
                                "Job %s: bootstrapped %d chunk-0 reference(s) for 0-cover archive",
                                job_id,
                                len(references),
                            )

                    if job.options.chain:
                        drain_finish()
                    chain = self._chain_for(job, gray, chunk[0]) if job.options.chain else []

                    if n + 1 < len(chunks):
                        next_entries = [by_index[i] for i in chunks[n + 1]]
                        next_prep = cpu.submit(self._prepare_chunk, next_entries, skin_color, stop_check, dark_tones)

                    if n == 0 and hair_prefetch is not None:
                        self._enqueue_hair_prefetch(
                            cpu,
                            hair_prefetch,
                            ref_color[:MAX_SERIES_REFERENCES],
                            chunks,
                            gray,
                            finished,
                            by_index,
                            stop_check,
                        )

                    t = time.perf_counter()
                    raw_images, gpu_seconds, chunk_failed = self._call_gpu(job, prepared, references, chain, skin)
                    gpu_wait += time.perf_counter() - t

                    if self.budget and gpu_seconds:
                        self.budget.record(gpu_seconds)
                        if n % 10 == 9:
                            self.budget.save()

                    drain_finish()
                    pending_finish = cpu.submit(
                        self._finish_chunk,
                        job,
                        n,
                        chunk[0],
                        prepared,
                        raw_images,
                        gpu_seconds,
                        chunk_failed,
                        palette,
                        enhance,
                        taken,
                        state,
                    )

                drain_finish()
                cpu.stop_idle()
            except BaseException:
                stop_prep.set()
                cpu.stop_idle()
                if pending_finish is not None:
                    try:
                        drain_finish()
                    except Exception:
                        log.exception("Job %s: failed finishing previous chunk while aborting", job_id)
                raise
            finally:
                stop_prep.set()
                cpu.stop_idle()

        if chunks:
            log.info(
                "Job %s: %d calls wall=%.1fs (gpu=%.1fs, prep_wait=%.1fs, finish_wait=%.1fs)",
                job_id,
                len(chunks),
                time.perf_counter() - t_chunks,
                gpu_wait,
                prep_wait,
                finish_wait,
            )
        failed = state["failed"]

        self._check_cancel(job_id)
        if self.budget:
            self.budget.save()
        if not bootstrapped_done:
            bootstrapped = self._bootstrap_references(job, gray)
            if bootstrapped and self.character_mask and job.options.palette_guard:
                palette = reference_palette(bootstrapped, cool_min_share=BOOTSTRAP_COOL_MIN_SHARE)
        if not ref_color and palette is not None and self.character_mask and job.options.palette_guard:
            self._guard_chunk0(job, gray, by_index, taken, set(failed), palette)
        if hair_active:
            store.update(job_id, message="Fixing hair and clothes colors")
            self._fix_hair(job, gray, ref_color, by_index, taken, set(failed), prefetch=hair_prefetch)
        elif not ref_color and self.hair_fixer is not None and job.options.hair_fix and bootstrapped:
            store.update(job_id, message="Fixing hair colors")
            self._fix_hair(
                job,
                gray,
                [],
                by_index,
                taken,
                set(failed),
                ref_images=bootstrapped,
                clothes=False,
                black_override=False,
            )
        store.update(job_id, persist=True, status=PACKAGING, message="Building the colored archive")
        size = self._package(job, source, by_index)
        store.storage.delete_prefix(layout.chunks(job_id))
        if self.budget:
            self.budget.refresh()  # and right after the last one, so the UI shows what's left
        note = f" ({len(failed)} pages left uncolored after errors)" if failed else ""
        store.update(
            job_id,
            persist=True,
            status=DONE,
            output_size=size,
            partial_pages=None,
            finished=time.time(),
            message=f"Done: {len(gray)} pages colored{note}",
        )
        # source.zip and the colored pages stay on local disk for previews until `cleanup`.

    def package_partial(self, job_id: str) -> Job:
        """Archive of what is finished so far, for a paused, failed or quota-waiting job: same name,
        entries and order as the upload, colored pages where finished and the original page
        everywhere else. Stored where the final archive goes; finishing the job replaces it."""
        with self.job_lock(job_id):
            job = self.store.get(job_id)
            if job is None:
                raise ValueError("That archive no longer exists.")
            if job.status == DONE:
                return job
            if job.status not in PARTIAL_OK:
                raise ValueError("Pause the job first; the pages in progress are still being colored.")
            ws = self.workspace(job_id)
            (ws / "pages").mkdir(parents=True, exist_ok=True)
            source = ws / "source.zip"
            if not source.exists():
                self.store.storage.download_file(self.store.layout.raw(job.id, job.name), source)
            by_index = {p.index: p for p in read_pages(source)}
            colored = len(self._restore_checkpoints(job) & by_index.keys())
            if not colored:
                raise ValueError("No pages are colored yet.")
            size = self._package(job, source, by_index)
            return self.store.update(job_id, persist=True, partial_pages=colored, output_size=size)

    # ---- helpers ----

    def _page_file(self, job: Job, index: int) -> Path | None:
        """Finished page on local disk (its extension may differ from the source's)."""
        matches = sorted((self.workspace(job.id) / "pages").glob(f"{index:05d}.*"))
        return matches[0] if matches else None

    def _restore_checkpoints(self, job: Job) -> set[int]:
        """Unpack every checkpoint from storage (after a restart nothing is on local disk) and
        return the page indices that are finished."""
        layout, storage = self.store.layout, self.store.storage
        pages_dir = self.workspace(job.id) / "pages"
        for key in storage.list(layout.chunks(job.id)):
            data = storage.read_bytes(key)
            if data is None:
                continue
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    name = PurePosixPath(info.filename).name  # our own files, but never trust paths
                    (pages_dir / name).write_bytes(zf.read(info))
        finished = set()
        for path in pages_dir.iterdir():
            if path.stem.isdigit():
                finished.add(int(path.stem))
        return finished

    def _chain_for(self, job: Job, gray: list[int], first: int) -> list[Image.Image]:
        """The last few finished pages before page index `first`."""
        before = [i for i in gray if i < first]
        chain = []
        for index in before[-CHAIN_PAGES:]:
            path = self._page_file(job, index)
            if path is not None:
                chain.append(Image.open(path).convert("RGB"))
        return chain

    def _bootstrap_references(self, job: Job, gray: list[int]) -> list[Image.Image]:
        """Cleanest finished pages from chunk 0, used as synthetic series references on 0-cover archives."""
        chunk0 = []
        for index in gray[: self.chunk_size]:
            path = self._page_file(job, index)
            if path is not None:
                with Image.open(path) as img:
                    chunk0.append(img.convert("RGB"))
        return pick_bootstrap_references(chunk0)

    def _skin_references(self) -> list[Image.Image]:
        """Skin reference pages from storage (`Layout.skin_references`), in name order. One listing
        per job; an unreadable file is skipped, and none at all just turns the skin pool off."""
        storage, prefix = self.store.storage, self.store.layout.skin_references()
        keys = sorted(k for k in storage.list(prefix) if PurePosixPath(k).suffix.lower() in SKIN_EXTS)
        images = []
        for key in keys[:MAX_SKIN_REFERENCES]:
            data = storage.read_bytes(key)
            if not data:
                continue
            try:
                images.append(Image.open(io.BytesIO(data)).convert("RGB"))
            except Exception as exc:  # a bad file must not stop the job
                log.warning("Skipping skin reference %s: %s", key, exc)
        return images

    def _prepare_chunk(
        self,
        entries: list[PageEntry],
        skin_color: SkinColor | None = None,
        stop_check: Callable[[], bool] = lambda: False,
        dark_tones: list[float] | None = None,
    ) -> _PreparedChunk | None:
        """Open a chunk's pages and compute CPU skin hints (bails early if `stop_check` trips)."""
        if stop_check():
            return None
        sources = [e.open() for e in entries]
        hints = None
        if skin_color is not None and self.skin_hinter is not None:
            raw_hints = []
            accepts_tones = (
                dark_tones is not None and "dark_tones" in inspect.signature(self.skin_hinter.hint).parameters
            )
            for s in sources:
                if stop_check():
                    return None
                if accepts_tones:
                    raw_hints.append(self.skin_hinter.hint(s.convert("RGB"), skin_color, dark_tones=dark_tones))
                else:
                    raw_hints.append(self.skin_hinter.hint(s.convert("RGB"), skin_color))
            hints = raw_hints if any(h is not None for h in raw_hints) else None
        return _PreparedChunk(entries, sources, hints)

    def _call_gpu(
        self,
        job: Job,
        prepared: _PreparedChunk,
        references: list[Image.Image],
        chain: list[Image.Image],
        skin: list[Image.Image] = (),
    ) -> tuple[list[Image.Image] | None, float, list[str]]:
        """Run one GPU call with transient-error retries. Returns (raw images or None, gpu_seconds, failed names)."""
        rgb_sources = [s.convert("RGB") for s in prepared.sources]
        last_error: Exception | None = None
        for attempt in range(3):
            self._check_cancel(job.id)
            try:
                result = self.gpu.colorize(
                    rgb_sources, references, chain, job.options, skin=skin, hints=prepared.hints
                )
            except QuotaExceeded:
                raise
            except Exception as exc:  # classify: quota waits, everything else retried
                wait = quota_retry_after(str(exc))
                if wait is not None:
                    raise QuotaExceeded(str(exc), wait) from exc
                last_error = exc
                log.warning("Job %s: GPU call failed (attempt %d): %s", job.id, attempt + 1, exc)
                time.sleep(5 * (attempt + 1))
                continue
            return result.images, result.gpu_seconds, []
        names = [e.name for e in prepared.entries]
        log.error("Job %s: stopping after 3 failed GPU attempts on pages %s: %s", job.id, names, last_error)
        raise GpuCallError(
            f"GPU call failed after 3 attempts on {names[0]}..{names[-1]}: {last_error}"
        ) from last_error

    def _finish_chunk(
        self,
        job: Job,
        n: int,
        first: int,
        prepared: _PreparedChunk,
        raw_images: list[Image.Image] | None,
        gpu_seconds: float,
        chunk_failed: list[str],
        palette: np.ndarray | None,
        enhance,
        taken: set[str],
        state: dict,
    ) -> None:
        """Palette guard, detail merge, encoding, checkpoint upload, and progress update (CPU only)."""
        if raw_images is None:
            outputs = [s.convert("RGB") for s in prepared.sources]
        else:
            hints = prepared.hints or [None] * len(prepared.sources)
            outputs = [
                restore_original_detail(
                    src,
                    self._guard(img, palette, hint if job.options.palette_guard else None),
                    enhance,
                    protect_hint=hint,
                )
                for src, img, hint in zip(prepared.sources, raw_images, hints, strict=True)
            ]
        self._save_chunk(job, first, prepared.entries, outputs, taken)
        state["failed"] = state["failed"] + chunk_failed
        state["done"] += len(prepared.entries)
        state["gpu"] = round(state["gpu"] + gpu_seconds, 1)
        updated = self.store.update(
            job.id,
            persist=n % 10 == 9,  # job.json every 10 calls; chunk files are the real resume points
            done_pages=state["done"],
            gpu_seconds=state["gpu"],
            failed_pages=state["failed"],
            message="Colorizing",
        )
        if self.on_progress:
            self.on_progress(updated)

    def _guard(
        self, image: Image.Image, palette: np.ndarray | None, hint: Image.Image | None = None
    ) -> Image.Image:
        """Palette and hinted-skin cool guard (CPU only); a failure leaves the page as colored."""
        if palette is not None and self.character_mask is not None:
            try:
                image = guard_cool_colors(image, palette, self.character_mask)[0]
            except Exception as exc:
                log.warning("Palette guard skipped: %s", exc)
        if hint is not None:
            try:
                image = guard_hinted_skin(image, hint)[0]
            except Exception as exc:
                log.warning("Hinted-skin guard skipped: %s", exc)
        return image

    def _guard_chunk0(
        self,
        job: Job,
        gray: list[int],
        by_index: dict[int, PageEntry],
        taken: set[str],
        failed: set[str],
        palette: np.ndarray,
    ) -> None:
        """Apply the bootstrapped cool-color guard to chunk-0 pages on 0-cover archives (they ran
        before the bootstrap palette existed). Changed pages are re-encoded in place."""
        fixed = 0
        for index in gray[: self.chunk_size]:
            if by_index[index].name in failed:
                continue
            path = self._page_file(job, index)
            if path is None:
                continue
            try:
                with Image.open(path) as img:
                    guarded, moved = guard_cool_colors(img.convert("RGB"), palette, self.character_mask)
            except Exception as exc:
                log.warning("Chunk-0 palette guard skipped on page %d: %s", index, exc)
                continue
            if moved > 0:
                data, ext = encode_page(guarded, by_index[index], taken)
                path.unlink()
                (path.parent / f"{index:05d}{ext}").write_bytes(data)
                fixed += 1
        if fixed:
            log.info("Job %s: guarded %d chunk-0 page(s) with bootstrap palette", job.id, fixed)

    def _save_chunk(
        self, job: Job, first: int, entries: list[PageEntry], outputs: list[Image.Image], taken: set[str]
    ) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            for entry, image in zip(entries, outputs, strict=True):
                data, ext = encode_page(image, entry, taken)
                path = self.workspace(job.id) / "pages" / f"{entry.index:05d}{ext}"
                path.write_bytes(data)
                zf.writestr(path.name, data)
        self.store.storage.write_bytes(self.store.layout.chunk(job.id, first), buf.getvalue(), "application/zip")

    @staticmethod
    def _enqueue_hair_prefetch(
        cpu: _CpuWorker,
        prefetch,
        ref_indices: list[int],
        chunks: list[list[int]],
        gray: list[int],
        finished: set[int],
        by_index: dict[int, PageEntry],
        stop_check: Callable[[], bool],
    ) -> None:
        """Queue cover and page identity extraction as low-priority idle tasks behind GPU calls."""
        gate = {"has_covers": True}

        for r_idx, page_idx in enumerate(ref_indices):

            def _prep_ref(r=r_idx, p=page_idx):
                if not stop_check() and not prefetch.failed:
                    prefetch.prepare_reference(r, by_index[p].open().convert("RGB"))

            cpu.add_idle(_prep_ref)

        def _finalize_refs():
            if not stop_check() and not prefetch.failed:
                gate["has_covers"] = prefetch.finalize_references()

        cpu.add_idle(_finalize_refs)

        page_order = [i for chunk in chunks for i in chunk] + [i for i in gray if i in finished]
        for page_idx in page_order:

            def _prep_page(p=page_idx):
                if not stop_check() and not prefetch.failed and gate["has_covers"]:
                    prefetch.prepare_page(p, by_index[p].open())

            cpu.add_idle(_prep_page)

    def _fix_hair(
        self,
        job: Job,
        gray: list[int],
        color: list[int],
        by_index: dict[int, PageEntry],
        taken: set[str],
        failed: set[str],
        prefetch=None,
        ref_images: list[Image.Image] | None = None,
        clothes: bool | None = None,
        black_override: bool = True,
    ) -> None:
        """Hair and clothes drift fix over the finished pages (CPU only). Changed pages are re-encoded in
        place; the checkpoints keep the uncorrected pages, so a resume runs the fix again."""
        pages = [i for i in gray if by_index[i].name not in failed and self._page_file(job, i) is not None]
        references = (
            list(ref_images)
            if ref_images is not None
            else [by_index[i].open().convert("RGB") for i in color[:MAX_SERIES_REFERENCES]]
        )
        kwargs: dict = {}
        if prefetch is not None:
            kwargs["prefetch"] = prefetch
        if not black_override:
            kwargs["black_override"] = False
        fixed = self.hair_fixer.fix(
            pages,
            gray=lambda i: by_index[i].open(),
            colored=lambda i: Image.open(self._page_file(job, i)).convert("RGB"),
            references=references,
            hair=job.options.hair_fix,
            clothes=job.options.clothes_fix if clothes is None else clothes,
            **kwargs,
        )
        for index, image in fixed.items():
            old = self._page_file(job, index)
            data, ext = encode_page(image, by_index[index], taken)
            old.unlink()
            (old.parent / f"{index:05d}{ext}").write_bytes(data)

    def _package(self, job: Job, source: Path, by_index: dict[int, PageEntry]) -> int:
        """Same entries and order as the upload; grayscale pages replaced by colored ones. A page
        re-encoded in another format keeps its folder and stem (`12.png` -> `12.jpg`)."""
        colored_by_name = {}
        for entry in by_index.values():
            path = self._page_file(job, entry.index)
            if path is not None:
                colored_by_name[entry.name] = path
        out = self.workspace(job.id) / "output.zip"
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                if info.is_dir():
                    continue
                p = PurePosixPath(info.filename)
                if p.is_absolute() or ".." in p.parts:
                    continue
                if info.filename in colored_by_name:
                    # Pages are already compressed (JPEG/WebP/PNG); deflating again only costs CPU.
                    page = colored_by_name[info.filename]
                    name = output_name(info.filename, page.suffix.lower())
                    dst.write(page, name, compress_type=zipfile.ZIP_STORED)
                else:
                    dst.writestr(info, src.read(info))
        self.store.storage.upload_file(self.store.layout.colored(job.id, job.name), out, "application/zip")
        size = out.stat().st_size
        out.unlink()
        return size

    def cleanup(self, keep_latest: int = 6) -> None:
        """Drop local workspaces of finished jobs beyond the newest few (Space disk is limited)."""
        finished = [j for j in self.store.list() if j.status in FINAL]
        known = {j.id for j in self.store.list()}
        for job in finished[keep_latest:]:
            shutil.rmtree(self.workspace(job.id), ignore_errors=True)
        if self.work_dir.exists():
            for d in self.work_dir.iterdir():
                if d.is_dir() and d.name not in known and d.name != "colab-pool":
                    shutil.rmtree(d, ignore_errors=True)

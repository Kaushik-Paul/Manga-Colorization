"""Manga Colorizer: Gradio app on a ZeroGPU Space.

Upload ZIP/CBZ archives, get them back colored under the exact same name. Jobs run in a
background worker and live in storage (GCS), so closing the tab, opening another one or a
Space restart never loses progress. The page is password protected (APP_PASSWORD secret);
a signed session token is remembered in the browser's localStorage.

Usage:
    Space:  app_file in the Space header (SPACE_METADATA in main/scripts/deploy_space.py) points here.
    Local:  uv run python main/app.py   (no GPU: UI work only; set APP_PASSWORD in .env)
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
for _lib in ("httpx", "httpcore", "PIL", "transformers", "torch", "gradio", "urllib3", "google"):
    logging.getLogger(_lib).setLevel(logging.WARNING)

import main.gpu as gpu  # noqa: E402,I001  (imports `spaces` before torch, loads the model)

import hashlib  # noqa: E402
import html  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import statistics  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import gradio as gr  # noqa: E402
from gradio.data_classes import FileData, ListFiles  # noqa: E402
from PIL import Image  # noqa: E402

from main import auth, probe  # noqa: E402
from main import storage as storage_mod  # noqa: E402
from main.archive import ArchiveError, page_names, read_page, read_pages  # noqa: E402
from main.config import settings  # noqa: E402
from main.gpu_client import DirectGpuClient, SpaceGpuClient  # noqa: E402
from main.jobs import (  # noqa: E402
    DONE, DOWNLOAD_URL_TTL, RUNNING, WAITING_QUOTA, Budget, Job, JobOptions, JobStore, LibraryItem, Worker,
)  # fmt: skip
from main.quota import HubQuota  # noqa: E402
from main.ui_assets import CSS, HEAD, THEME  # noqa: E402
from main.ui_render import JobView, human_duration, job_list, library_list, status_bar  # noqa: E402

log = logging.getLogger("app")

GPU_CONCURRENCY = "gpu"  # one GPU call at a time, whichever endpoint asks
STORAGE_FREE_TIER_BYTES = 5 * 1024**3  # GCS always-free: 5 GB-month (GCP's GB = 2^30 bytes)
SESSION_KEY = "manga-colorizer-session"
# BrowserState's secret ships in the page config, so it protects nothing; the session token's
# own HMAC is what counts. It only has to be stable so stored sessions survive restarts.
BROWSER_STATE_SECRET = "manga-colorizer-browser-state-v1"
SIGNED_OUT = "signed-out"  # BrowserState ignores empty values, so logging out stores this instead
PRESET_LABELS = {"Off": "off", "Subtle": "subtle", "Medium": "medium"}
DEFAULT_CALL_SECONDS = 25.0  # wall time per GPU call before we have measurements

STORAGE = storage_mod.from_settings()
STORE = JobStore(STORAGE)
STORE.load()
BUDGET = Budget(STORAGE, settings.daily_gpu_budget_minutes * 60)  # fallback when the Hub can't be read
QUOTA_RESERVE_S = settings.gpu_quota_reserve_minutes * 60
QUOTA = HubQuota(os.environ.get("HF_TOKEN"), QUOTA_RESERVE_S, fallback=BUDGET)  # real ZeroGPU quota
CALL_TIMES: dict[str, list[float]] = {}  # job id -> wall-clock time of each finished GPU call (ETA)
LIMITER = auth.LoginLimiter()


def _on_progress(job: Job) -> None:
    CALL_TIMES.setdefault(job.id, []).append(time.time())
    del CALL_TIMES[job.id][:-12]


def _gpu_client():
    space_id, token = os.environ.get("SPACE_ID"), os.environ.get("HF_TOKEN")
    if space_id and token:
        return SpaceGpuClient(space_id, token)
    log.warning("SPACE_ID/HF_TOKEN not set: GPU calls run in-process (local development only)")
    return DirectGpuClient()


WORKER = Worker(
    STORE,
    _gpu_client(),
    Path(settings.work_dir),
    chunk_size=settings.max_pages_per_call,
    on_progress=_on_progress,
    budget=QUOTA,
    estimate_call_seconds=settings.gpu_base_seconds + settings.max_pages_per_call * 3.5,
)
WORKER.start()


# ---------------------------------------------------------------- helpers


def _authed(token: str | None) -> bool:
    return auth.verify_session(token)


def _client_id(request: gr.Request | None) -> str:
    if request is None:
        return "unknown"
    forwarded = request.headers.get("x-forwarded-for", "") if request.headers else ""
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _keep_original_name(component: gr.File) -> gr.File:
    """Gradio strips characters like [ ] from uploaded files' paths; the browser still reports
    the real name in FileData.orig_name. Hand handlers (path, original name) pairs instead."""
    base = component.preprocess

    def preprocess(payload):
        result = base(payload)
        if payload is None or result is None:
            return result
        datas = list(payload.root) if isinstance(payload, ListFiles) else [payload]
        paths = result if isinstance(result, list) else [result]
        pairs = []
        for data, path in zip(datas, paths, strict=True):
            name = (data.orig_name if isinstance(data, FileData) else None) or Path(str(path)).name
            pairs.append((str(path), Path(name).name))  # browsers send a base name; be safe anyway
        return pairs

    component.preprocess = preprocess
    return component


_URLS: dict[str, tuple[str, float]] = {}
_URL_LOCK = threading.Lock()


def _download_url(job: Job) -> str | None:
    """Signed URLs are cached so the job list doesn't change (and re-render) every tick."""
    with _URL_LOCK:
        cached = _URLS.get(job.id)
        if cached and cached[1] - time.time() > 3600:
            return cached[0]
    try:
        url = STORE.download_url(job.id)
    except Exception:  # storage hiccup: show the card without a link this time
        log.exception("Could not sign a download URL for %s", job.id)
        return None
    if url:
        with _URL_LOCK:
            _URLS[job.id] = (url, time.time() + 12 * 3600)
    return url


def _signed(key: str, name: str) -> str | None:
    """Signed download URL for any stored object (Library tab), cached like `_download_url`."""
    with _URL_LOCK:
        cached = _URLS.get(key)
        if cached and cached[1] - time.time() > 3600:
            return cached[0]
    try:
        url = STORAGE.download_url(key, name, DOWNLOAD_URL_TTL)
    except Exception:
        log.exception("Could not sign a download URL for %s", key)
        return None
    with _URL_LOCK:
        _URLS[key] = (url, time.time() + 12 * 3600)
    return url


_LIBRARY: dict[str, tuple[float, list[LibraryItem]]] = {}
LIBRARY_CACHE_SECONDS = 60  # one bucket listing per minute at most (GCS class A ops are metered)


def _library_items(force: bool = False) -> list[LibraryItem]:
    cached = _LIBRARY.get("items")
    if force or cached is None or time.time() - cached[0] > LIBRARY_CACHE_SECONDS:
        cached = (time.time(), STORE.library())
        _LIBRARY["items"] = cached
    return cached[1]


def render_library(token: str | None):
    if not _authed(token):
        return gr.skip()
    try:
        items = _library_items()
    except Exception as exc:
        log.exception("Could not list the bucket")
        return f"<p class='mc-panel-sub'>Couldn't list the bucket: {html.escape(str(exc))}</p>"
    return library_list(items, {i.key: _signed(i.key, i.name) for i in items})


def _eta(job: Job) -> float | None:
    if job.status != RUNNING or not job.to_color:
        return None
    times = CALL_TIMES.get(job.id, [])
    intervals = [b - a for a, b in zip(times, times[1:], strict=False)]
    per_call = statistics.median(intervals) if intervals else DEFAULT_CALL_SECONDS
    remaining_calls = math.ceil((job.to_color - job.done_pages) / settings.max_pages_per_call)
    return remaining_calls * per_call


def _worker_state(jobs: list[Job]) -> str:
    running = [j for j in jobs if j.status in (RUNNING, "preparing", "packaging")]
    if running:
        name = running[0].name
        return f"Colorizing {name[:28] + '…' if len(name) > 29 else name}"
    waiting = [j for j in jobs if j.status == WAITING_QUOTA and j.wait_until]
    if waiting:
        return f"Paused for quota ({human_duration(min(j.wait_until for j in waiting) - time.time())})"
    queued = sum(j.status == "queued" for j in jobs)
    return f"{queued} queued" if queued else "Idle"


def _storage_bytes() -> int | None:
    try:
        return STORAGE.usage_bytes()
    except Exception:
        log.exception("Could not read bucket usage")
        return None


def _render(selected: str | None) -> tuple[str, str]:
    jobs = STORE.list()
    views = [
        JobView(j, eta_seconds=_eta(j), download_url=_download_url(j) if j.status == DONE else None,
                selected=j.id == selected)
        for j in jobs
    ]  # fmt: skip
    # Page polls only re-read the quota every 5 min; the worker refreshes it around jobs.
    stats = status_bar(
        QUOTA.snapshot(max_age=300), QUOTA_RESERVE_S, _storage_bytes(), STORAGE_FREE_TIER_BYTES,
        _worker_state(jobs),
    )
    return job_list(views), stats


def _thumb(path: Path, width: int) -> Image.Image:
    img = Image.open(path)
    img.thumbnail((width, width * 2))
    return img.convert("RGB")


def _ensure_local(job: Job) -> Path:
    """Workspace with the source archive and colored pages (re-downloaded after a restart)."""
    ws = WORKER.workspace(job.id)
    pages_dir = ws / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    source = ws / "source.zip"
    if not source.exists():
        STORAGE.download_file(STORE.layout.raw(job.id, job.name), source)
    if job.status == DONE and not any(pages_dir.iterdir()):
        colored = ws / "colored.zip"
        STORAGE.download_file(STORE.layout.colored(job.id, job.name), colored)
        originals = {e.index: e.data for e in read_pages(source)}
        for entry in read_pages(colored):
            if originals.get(entry.index) != entry.data:  # only pages that were colorized
                (pages_dir / f"{entry.index:05d}{entry.ext}").write_bytes(entry.data)
        colored.unlink()
    return ws


# ---------------------------------------------------------------- handlers


def _views(authed: bool, error: str = ""):
    return (
        gr.update(visible=not authed),
        gr.update(visible=authed),
        gr.Timer(active=authed),
        gr.update(value=error, visible=bool(error)),
    )


def restore(token: str | None):
    """Page load: a valid remembered session skips the password screen."""
    if not auth.configured():
        return (*_views(False, "The app password isn't configured (APP_PASSWORD secret)."), SIGNED_OUT)
    authed = _authed(token)
    return (*_views(authed), token if authed else SIGNED_OUT)


def login(password: str, request: gr.Request):
    client = _client_id(request)
    wait = LIMITER.retry_after(client)
    if wait:
        return (*_views(False, f"Too many attempts. Try again in {human_duration(wait)}."), "", gr.skip())
    if not auth.configured():
        return (*_views(False, "The app password isn't configured (APP_PASSWORD secret)."), "", gr.skip())
    ok = auth.check_password(password or "")
    LIMITER.record(client, ok)
    if not ok:
        return (*_views(False, "Wrong password."), "", gr.skip())
    return (*_views(True), "", auth.issue_session())


def logout():
    return (*_views(False), SIGNED_OUT, "")


def refresh(token: str | None, selected: str | None, last_sig: str):
    if not _authed(token):
        return gr.skip(), gr.skip(), last_sig
    jobs_html, stats_html = _render(selected)
    sig = hashlib.sha1((jobs_html + stats_html).encode()).hexdigest()
    if sig == last_sig:
        return gr.skip(), gr.skip(), last_sig  # unchanged: don't touch the DOM (no flicker)
    return jobs_html, stats_html, sig


def describe_uploads(files, token: str | None):
    if not files or not _authed(token):
        return gr.update(value="", visible=False)
    lines = []
    quota = QUOTA.snapshot(max_age=300)
    for path, name in files:
        try:
            n = len(page_names(Path(path)))
            calls = math.ceil(n / settings.max_pages_per_call)
            est = calls * (settings.max_pages_per_call * 2.9 + 1.5) / 60
            left = f" (of {quota.left_s / 60:.1f} min left today)" if quota else ""
            lines.append(f"**{name}** · {n} pages · about {est:.1f} GPU min{left}")
        except (ArchiveError, zipfile.BadZipFile, OSError):
            lines.append(f"**{name}** · not a readable ZIP/CBZ archive")
    return gr.update(value="\n\n".join(lines), visible=True)


def start(files, preset_label: str, variety: bool, chain: bool, token: str | None):
    if not _authed(token):
        raise gr.Error("Your session expired. Reload the page and log in again.")
    if not files:
        raise gr.Error("Choose a ZIP or CBZ archive first.")
    options = JobOptions(color_preset=PRESET_LABELS.get(preset_label, "subtle"), background_variety=variety,
                         chain=chain)  # fmt: skip
    queued, problems = [], []
    for path, name in files:
        try:
            STORE.create(Path(path), name, options)
            queued.append(name)
        except (ArchiveError, ValueError, storage_mod.StorageError) as exc:
            problems.append(f"{name}: {exc}")
        finally:
            Path(path).unlink(missing_ok=True)  # don't leave the upload in Gradio's cache
    for p in problems:
        gr.Warning(p)
    if queued:
        gr.Info(f"Queued {len(queued)} archive{'s' if len(queued) > 1 else ''}. You can close this tab.")
    return None, gr.update(value="", visible=False)


def job_action(command: str, token: str | None, selected: str | None):
    """Buttons on job cards: '<action>:<job id>:<timestamp>' from the page script."""
    if not _authed(token):
        raise gr.Error("Your session expired. Reload the page and log in again.")
    try:
        action, job_id, _ = (command or "").split(":", 2)
    except ValueError:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if action == "library":  # refresh button on the Library tab
        _LIBRARY.clear()
        return selected, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if action == "libdel":  # Library tab: the job and its files, or orphaned files
        stored = next((i for i in _library_items() if i.job_id == job_id), None)
        try:
            STORE.delete_stored(job_id)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        _LIBRARY.clear()
        gr.Info(f"Deleted {stored.name if stored else job_id}")
        if selected == job_id:
            return None, gr.update(visible=False), [], None, ""
        return selected, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if action == "quota":  # refresh button on the quota pill
        if QUOTA.refresh() is None:
            gr.Warning("Couldn't read the GPU quota from Hugging Face right now.")
        return selected, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    job = STORE.get(job_id)
    if job is None:
        gr.Warning("That archive no longer exists.")
        return selected, gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if action == "cancel":
        STORE.cancel(job_id)
        gr.Info("Cancelling after the current batch of pages.")
    elif action == "retry":
        STORE.retry(job_id)
        gr.Info("Resuming. Finished pages are kept.")
    elif action == "delete":
        try:
            STORE.delete(job_id)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        _LIBRARY.clear()
        gr.Info(f"Deleted {job.name}")
        if selected == job_id:
            return None, gr.update(visible=False), [], None, ""
    elif action == "preview":
        return job_id, *_preview(job)
    return selected, gr.skip(), gr.skip(), gr.skip(), gr.skip()


def _preview(job: Job):
    try:
        ws = _ensure_local(job)
    except Exception as exc:
        log.exception("Preview of %s failed", job.id)
        raise gr.Error(f"Couldn't load the preview: {exc}") from exc
    pages = sorted((ws / "pages").iterdir())
    names = page_names(ws / "source.zip")
    items = []
    for p in pages[:240]:
        index = int(p.stem)
        items.append((_thumb(p, 360), names[index - 1] if index <= len(names) else p.name))
    title = (
        "<h2 class='mc-panel-title'>Preview</h2><p class='mc-panel-sub'>"
        f"{len(pages)} colored pages · click a page to compare it with the original</p>"
    )
    slider = _compare(ws, pages[0]) if pages else None
    return gr.update(visible=True), items, slider, title


def _compare(ws: Path, colored: Path):
    names = page_names(ws / "source.zip")
    index = int(colored.stem)
    before = Image.open(io.BytesIO(read_page(ws / "source.zip", names[index - 1]))).convert("RGB")
    after = Image.open(colored).convert("RGB")
    before.thumbnail((1100, 1600))
    return before, after.resize(before.size, Image.LANCZOS)


def select_page(selected: str | None, token: str | None, evt: gr.SelectData):
    if not _authed(token) or not selected:
        return gr.skip()
    ws = WORKER.workspace(selected)
    pages = sorted((ws / "pages").iterdir()) if (ws / "pages").exists() else []
    if evt.index >= len(pages) or not (ws / "source.zip").exists():
        return gr.skip()
    return _compare(ws, pages[evt.index])


def close_preview():
    return None, gr.update(visible=False), [], None


def gpu_handoff(handoff_id: str, key: str) -> dict:
    """Hidden endpoint the background worker calls on its own Space (see main/gpu.py)."""
    if not auth.verify_internal(key):
        raise gr.Error("Unauthorized.")
    try:
        return gpu.HANDOFF.execute(handoff_id)
    except KeyError as exc:
        raise gr.Error(str(exc)) from exc


# ---------------------------------------------------------------- layout

BRAND = """
<div class="mc-brand">
  <div class="mc-logo">🎨</div>
  <div><h1 class="mc-title">Manga Colorizer</h1>
  <p class="mc-sub">ZIP/CBZ in, colored ZIP/CBZ out · same name, same pages</p></div>
</div>"""

LOGIN_HEAD = """
<div class="mc-login-head">
  <div class="mc-logo">🎨</div>
  <h1>Manga Colorizer</h1>
  <p>Enter the password to continue.<br>This device stays signed in for 30 days.</p>
</div>"""


def build_ui() -> gr.Blocks:
    # Gradio's upload route is open to anyone who can reach the Space (it is public), so files
    # that never become a job are swept from its cache: every 30 min, anything older than 2 h.
    # Job files live in settings.work_dir and the bucket, which this doesn't touch.
    with gr.Blocks(
        title="Manga Colorizer", theme=THEME, css=CSS, head=HEAD, delete_cache=(1800, 7200)
    ) as demo:
        session = gr.BrowserState("", storage_key=SESSION_KEY, secret=BROWSER_STATE_SECRET)
        selected = gr.State(None)
        last_sig = gr.State("")
        timer = gr.Timer(2.0, active=False)

        with gr.Column(visible=True, elem_classes="mc-login-wrap") as login_view:
            with gr.Column(elem_classes=["mc-panel", "mc-login"]):
                gr.HTML(LOGIN_HEAD)
                password = gr.Textbox(
                    label="Password", type="password", placeholder="Password", show_label=False, autofocus=True
                )
                login_btn = gr.Button("Unlock", variant="primary", size="lg")
                login_error = gr.Markdown(visible=False, elem_classes="mc-login-error")

        with gr.Column(visible=False) as app_view:
            with gr.Row(elem_classes="mc-header", equal_height=True):
                gr.HTML(BRAND)
                logout_btn = gr.Button("Log out", size="sm", variant="secondary", scale=0, min_width=90)
            stats = gr.HTML(elem_id="mc-stats-src", elem_classes="mc-hidden")
            gr.HTML('<div id="mc-stats-view"></div>')  # patched in place from the hidden copy
            with gr.Tabs(elem_classes="mc-tabs"):
                with gr.Tab("Colorize"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=4, elem_classes="mc-panel"):
                            gr.HTML(
                                "<h2 class='mc-panel-title'>New archive</h2><p class='mc-panel-sub'>"
                                "ZIP or CBZ, one or several. Pages that are already colored (like the cover) guide "
                                "the colors and stay unchanged.</p>"
                            )
                            uploads = _keep_original_name(
                                gr.File(
                                    label="Archives",
                                    file_count="multiple",
                                    file_types=[".zip", ".cbz"],
                                    type="filepath",
                                    elem_classes="mc-upload",
                                )
                            )
                            upload_info = gr.Markdown(visible=False, elem_classes="mc-note")
                            with gr.Accordion("Options", open=False):
                                preset = gr.Radio(
                                    list(PRESET_LABELS), value="Subtle", label="Color boost",
                                    info="Richer, deeper colors after colorizing (no extra GPU time)",
                                )  # fmt: skip
                                variety = gr.Checkbox(
                                    value=True, label="Background variety",
                                    info="Borrow colors from a generic scene library so backgrounds aren't all alike",
                                )  # fmt: skip
                                chain = gr.Checkbox(
                                    value=False, label="Carry colors from page to page (experimental)",
                                    info="Uses recent pages as extra references; about 13% more GPU time",
                                )  # fmt: skip
                            start_btn = gr.Button("Start colorizing", variant="primary", size="lg")
                            gr.Markdown(
                                "Jobs run on the server: close the tab whenever you like and check back from "
                                "any device. Files are kept for 30 days.",
                                elem_classes="mc-note",
                            )
                        with gr.Column(scale=6, elem_classes="mc-panel"):
                            gr.HTML("<h2 class='mc-panel-title'>Archives</h2>")
                            jobs_html = gr.HTML(elem_id="mc-jobs-src", elem_classes="mc-hidden")
                            gr.HTML('<div id="mc-jobs-view"></div>')  # see ui_assets.HEAD

                    with gr.Column(visible=False, elem_classes="mc-panel") as preview_view:
                        with gr.Row(equal_height=False, elem_classes="mc-preview-head"):
                            preview_title = gr.HTML()
                            close_btn = gr.Button("Close", size="sm", variant="secondary", scale=0, min_width=80)
                        with gr.Row(equal_height=False):
                            gallery = gr.Gallery(
                                show_label=False, columns=3, height=560, allow_preview=False,
                                object_fit="contain", scale=3, min_width=280,
                            )  # fmt: skip
                            slider = gr.ImageSlider(
                                label="Original / colored", height=560, scale=2, type="pil", min_width=280
                            )
                with gr.Tab("Library") as library_tab:
                    with gr.Column(elem_classes="mc-panel"):
                        library_html = gr.HTML()

            # Job-card buttons (HTML) talk to these through the page script in ui_assets.HEAD.
            action_box = gr.Textbox(elem_id="mc-action", elem_classes="mc-hidden", show_label=False)
            action_btn = gr.Button(elem_id="mc-action-go", elem_classes="mc-hidden")

        view_outputs = [login_view, app_view, timer, login_error]
        refresh_io = dict(inputs=[session, selected, last_sig], outputs=[jobs_html, stats, last_sig])

        demo.load(restore, inputs=session, outputs=[*view_outputs, session]).then(refresh, **refresh_io)
        for trigger in (login_btn.click, password.submit):
            trigger(
                login, inputs=password, outputs=[*view_outputs, password, session], concurrency_limit=None
            ).then(lambda: "", outputs=last_sig).then(refresh, **refresh_io)
        logout_btn.click(logout, outputs=[*view_outputs, session, last_sig])
        timer.tick(refresh, **refresh_io, queue=False, show_progress="hidden")
        uploads.change(
            describe_uploads, inputs=[uploads, session], outputs=upload_info, queue=False, show_progress="hidden"
        )
        start_btn.click(
            start, inputs=[uploads, preset, variety, chain, session], outputs=[uploads, upload_info],
            concurrency_limit=2,
        ).then(refresh, **refresh_io)  # fmt: skip
        action_btn.click(
            job_action,
            inputs=[action_box, session, selected],
            outputs=[selected, preview_view, gallery, slider, preview_title],
            concurrency_limit=4,
        ).then(lambda: "", outputs=last_sig).then(refresh, **refresh_io).then(
            render_library, inputs=session, outputs=library_html, show_progress="hidden"
        )
        library_tab.select(render_library, inputs=session, outputs=library_html, show_progress="hidden")
        gallery.select(select_page, inputs=[selected, session], outputs=slider)
        close_btn.click(close_preview, outputs=[selected, preview_view, gallery, slider]).then(
            lambda: "", outputs=last_sig
        ).then(refresh, **refresh_io)

        with gr.Column(visible=False):
            handoff_id, key, handoff_out = gr.Textbox(), gr.Textbox(), gr.JSON()
            handoff_btn = gr.Button()
        handoff_btn.click(
            gpu_handoff,
            inputs=[handoff_id, key],
            outputs=handoff_out,
            api_name="gpu_handoff",
            concurrency_limit=1,
            concurrency_id=GPU_CONCURRENCY,
        )
        probe.register(GPU_CONCURRENCY)
    return demo


if __name__ == "__main__":
    build_ui().queue(default_concurrency_limit=4).launch(
        show_api=False,
        ssr_mode=False,
        max_file_size=f"{settings.max_upload_mb}mb",
        blocked_paths=[settings.work_dir],
    )

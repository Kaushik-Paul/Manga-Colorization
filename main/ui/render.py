"""HTML for the job list and the status bar. Pure functions (no Gradio), so they are testable.

Everything user-supplied (archive names, error messages) goes through `html.escape`: the
Space is public, and a crafted file name must not be able to inject markup or script.
Buttons carry `data-job-action="<action>:<job id>"`; a small script in the page head forwards
clicks to a hidden Gradio button (see `main/ui/assets.py`). Cards and pills carry `data-key`, so
that script can patch the visible copy in place instead of replacing it (no flashing).
"""

from __future__ import annotations

import html
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from main.jobs import (
    ACTIVE,
    CANCELLED,
    DONE,
    FAILED,
    PACKAGING,
    PARTIAL_OK,
    PREPARING,
    QUEUED,
    RUNNING,
    WAITING_QUOTA,
    Job,
    LibraryItem,
)  # fmt: skip
from main.quota import QuotaSnapshot

STATUS_LABELS = {
    QUEUED: ("Queued", "queued"),
    PREPARING: ("Preparing", "running"),
    RUNNING: ("Colorizing", "running"),
    WAITING_QUOTA: ("Waiting for GPU quota", "waiting"),
    PACKAGING: ("Packaging", "running"),
    DONE: ("Done", "done"),
    FAILED: ("Failed", "failed"),
    CANCELLED: ("Paused", "cancelled"),
}


def human_bytes(n: float | None) -> str:
    if n is None:
        return "–"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def human_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "–"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, s = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {s:02d}s"
    hours, m = divmod(minutes, 60)
    return f"{hours}h {m:02d}m"


def relative_time(ts: float | None, now: float | None = None) -> str:
    if not ts:
        return ""
    delta = (now or time.time()) - ts
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta // 60)} min ago"
    if delta < 86400:
        return f"{int(delta // 3600)} h ago"
    return time.strftime("%d %b", time.gmtime(ts))


def _button(action: str, job_id: str, label: str, kind: str = "ghost", confirm: str | None = None) -> str:
    attrs = f'data-job-action="{html.escape(action)}:{html.escape(job_id)}"'
    if confirm:
        attrs += f' data-confirm="{html.escape(confirm)}"'
    return f'<button type="button" class="mc-btn mc-btn-{kind}" {attrs}>{html.escape(label)}</button>'


COLAB_URL = "https://colab.research.google.com"
COLAB_PAUSED_TEXT = "Colab paused after refusal — check Colab in browser"


def _format_refusal_time(ts: Any, now: float | None = None) -> str:
    if ts is None or ts == "":
        return "unknown time"
    epoch: float | None = None
    if isinstance(ts, (int, float)):
        epoch = float(ts)
    elif isinstance(ts, str):
        try:
            epoch = float(ts)
        except ValueError:
            try:
                epoch = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
            except ValueError:
                return ts
    if epoch is None:
        return str(ts)
    utc = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(epoch))
    rel = relative_time(epoch, now)
    return f"{utc} ({rel})" if rel else utc


def colab_refusal_banner(refusal: dict[str, Any] | None, now: float | None = None) -> str:
    """Red/warning banner shown whenever `colab-pool/refused.json` exists; empty string when absent."""
    if not refusal:
        return ""
    source = html.escape(str(refusal.get("source") or "unknown"))
    when = html.escape(_format_refusal_time(refusal.get("timestamp"), now))
    status_code = refusal.get("status_code")
    reason = html.escape(str(refusal.get("reason") or "Allocation refused"))
    status_part = f"HTTP {html.escape(str(status_code))} · " if status_code is not None else ""
    confirm = (
        f"Have you checked {COLAB_URL} in your browser? "
        "Resetting deletes colab-pool/refused.json and resumes Colab fallback."
    )
    return (
        '<div class="mc-banner mc-banner-danger" data-key="colab-refusal-banner" role="alert">'
        '<div class="mc-banner-body">'
        '<div class="mc-banner-head">'
        "<strong>Colab fallback paused after refusal</strong>"
        f'<span class="mc-chip mc-chip-failed">Tripped by {source}</span>'
        "</div>"
        f'<p class="mc-banner-meta">{status_part}{reason} · {when}</p>'
        '<p class="mc-banner-hint">Jobs continue on ZeroGPU only until you check Google Colab '
        "and reset the shared lock.</p>"
        "</div>"
        '<div class="mc-banner-actions">'
        f'<a class="mc-btn" href="{COLAB_URL}" target="_blank" rel="noopener noreferrer">Open Google Colab ↗</a>'
        f'{_button("colab_reset", "-", "Reset Colab Lock", kind="danger", confirm=confirm)}'
        "</div></div>"
    )


@dataclass
class JobView:
    job: Job
    eta_seconds: float | None = None
    download_url: str | None = None
    selected: bool = False
    colab_paused: bool = False


def job_card(view: JobView, now: float | None = None) -> str:
    job, now = view.job, now or time.time()
    label, tone = STATUS_LABELS.get(job.status, (job.status, "queued"))
    pct = round(job.progress * 100)
    name = html.escape(job.name)

    meta = [human_bytes(job.size_bytes)]
    if job.total_pages:
        meta.append(f"{job.total_pages} pages")
        if job.color_pages:
            meta.append(f"{job.color_pages} already in color")
    if job.gpu_seconds:
        meta.append(f"GPU {human_duration(job.gpu_seconds)}")
    meta.append(relative_time(job.created, now))

    if job.status in (RUNNING, PREPARING, PACKAGING) and view.eta_seconds:
        detail = f"{html.escape(job.message)} · about {human_duration(view.eta_seconds)} left"
    elif job.status == WAITING_QUOTA and job.wait_until:
        detail = f"{html.escape(job.message)} (in {human_duration(job.wait_until - now)})"
    elif job.status == DONE and job.started and job.finished:
        detail = f"{html.escape(job.message)} in {human_duration(job.finished - job.started)}"
    else:
        detail = html.escape(job.message or "")
    if (
        view.colab_paused
        and job.status in (QUEUED, WAITING_QUOTA)
        and "Colab paused after refusal" not in (job.message or "")
    ):
        sep = " · " if detail else ""
        detail += f'{sep}<span class="mc-bad">{html.escape(COLAB_PAUSED_TEXT)}</span>'
    if job.failed_pages:
        detail += f' <span class="mc-warn">· {len(job.failed_pages)} pages kept uncolored</span>'

    actions = []
    if view.download_url and (job.status == DONE or job.partial_pages):
        so_far = "" if job.status == DONE else f" ({job.partial_pages}/{job.to_color} colored)"
        actions.append(
            f'<a class="mc-btn mc-btn-primary" href="{html.escape(view.download_url)}" '
            f'rel="noopener" download>Download {html.escape(_ext(job.name))}{so_far}</a>'
        )
    if job.status in PARTIAL_OK and job.done_pages > (job.partial_pages or 0):
        # Colored pages + the untouched rest, same entries and order; replaced when the job finishes.
        partial_label = "Update download" if job.partial_pages else "Download so far"
        actions.append(_button("partial", job.id, partial_label))
    if job.status in (DONE, RUNNING, PACKAGING) or (job.status == WAITING_QUOTA and job.done_pages):
        actions.append(_button("preview", job.id, "Preview"))
    if job.status in (QUEUED, PREPARING, RUNNING, WAITING_QUOTA):
        actions.append(_button("cancel", job.id, "Pause"))
    if job.status in (FAILED, CANCELLED):
        actions.append(_button("retry", job.id, "Resume", kind="primary"))
    if job.status in (DONE, FAILED, CANCELLED, QUEUED, WAITING_QUOTA):
        actions.append(
            _button(
                "delete",
                job.id,
                "Delete",
                kind="danger",
                confirm=f"Delete “{job.name}” and its files from storage? This can't be undone.",
            )
        )

    error = ""
    if job.status == FAILED and job.error:
        error = f'<details class="mc-error"><summary>Details</summary><pre>{html.escape(job.error)}</pre></details>'

    progress = ""
    if job.status not in (DONE, CANCELLED) or pct < 100:
        progress = (
            f'<div class="mc-progress mc-progress-{tone}" role="progressbar" aria-valuenow="{pct}" '
            f'aria-valuemin="0" aria-valuemax="100"><span style="width:{pct}%"></span></div>'
        )
    counts = f"{job.done_pages}/{job.to_color} pages" if job.to_color and job.status != DONE else ""

    return f"""
<article class="mc-job mc-job-{tone}{" mc-job-selected" if view.selected else ""}" data-key="job-{html.escape(job.id)}">
  <header class="mc-job-head">
    <h3 class="mc-job-name" title="{name}">{name}</h3>
    <span class="mc-chip mc-chip-{tone}">{html.escape(label)}</span>
  </header>
  {progress}
  <div class="mc-job-detail"><span>{detail}</span><span class="mc-job-count">{counts}</span></div>
  <div class="mc-job-meta">{" · ".join(html.escape(m) for m in meta if m)}</div>
  {error}
  <div class="mc-job-actions">{"".join(actions)}</div>
</article>"""


def _ext(name: str) -> str:
    return name.rsplit(".", 1)[-1].upper() if "." in name else "file"


ARCHIVES_DAYS = 7  # the Colorize tab lists active jobs plus jobs that finished or stopped this recently


def recent_jobs(jobs: list[Job], now: float | None = None) -> list[Job]:
    """Jobs for the Colorize tab's Archives panel: every active one (queued, running, waiting for
    quota, ...) and the ones done, paused or failed in the last `ARCHIVES_DAYS` days. Older ones are
    still in the Library tab while the bucket keeps them."""
    cutoff = (now or time.time()) - ARCHIVES_DAYS * 86400
    return [j for j in jobs if j.status in ACTIVE or (j.finished or j.updated or j.created) >= cutoff]


def job_list(views: list[JobView], now: float | None = None, hidden: int = 0) -> str:
    """`hidden`: jobs left out by `recent_jobs`, so the panel can point to the Library tab."""
    older = (
        f'<p class="mc-jobs-more">Older archives are in the Library tab ({hidden}).</p>' if hidden else ""
    )
    if not views:
        if hidden:
            return f"""
<div class="mc-empty">
  <div class="mc-empty-art">🎨</div>
  <p><strong>Nothing in the last {ARCHIVES_DAYS} days.</strong></p>
  <p>Drop a ZIP or CBZ on the left. Older archives are in the Library tab.</p>
</div>"""
        return """
<div class="mc-empty">
  <div class="mc-empty-art">🎨</div>
  <p><strong>No archives yet.</strong></p>
  <p>Drop a ZIP or CBZ on the left. Colored pages (like the cover) guide the colors,
  and the finished archive keeps the exact same name.</p>
</div>"""
    return '<div class="mc-jobs">' + "".join(job_card(v, now) for v in views) + older + "</div>"


def stat_pill(
    label: str, value: str, tone: str = "", hint: str = "", fill: float | None = None, sub: str = "", action: str = ""
) -> str:
    bar = ""
    if fill is not None:
        pct = max(0, min(100, round(fill * 100)))
        bar = f'<div class="mc-meter"><span style="width:{pct}%"></span></div>'
    title = f' title="{html.escape(hint)}"' if hint else ""
    button = ""
    if action:
        button = (
            f'<button type="button" class="mc-icon-btn" data-job-action="{html.escape(action)}:-" '
            'title="Refresh" aria-label="Refresh">↻</button>'
        )
    sub_html = f'<div class="mc-stat-sub">{html.escape(sub)}</div>' if sub else ""
    return (
        f'<div class="mc-stat mc-stat-{tone}" data-key="stat-{html.escape(label)}"{title}>'
        f'<div class="mc-stat-label"><span>{html.escape(label)}</span>{button}</div>'
        f'<div class="mc-stat-value">{html.escape(value)}</div>{sub_html}{bar}</div>'
    )


def quota_pill(quota: QuotaSnapshot, reserve_s: float, now: float | None = None) -> str:
    """ZeroGPU quota left today, from the Hub's billing numbers (see main/quota.py)."""
    now = now or time.time()
    left_min, limit_min = quota.left_s / 60, quota.limit_s / 60
    resets = time.strftime("%H:%M UTC", time.gmtime(quota.resets_at))
    return stat_pill(
        "GPU left today",
        f"{left_min:.1f} / {limit_min:.0f} min",
        "warn" if quota.left_s < reserve_s + 300 else "",
        f"Your ZeroGPU quota from Hugging Face billing, all Spaces included. Jobs pause "
        f"{reserve_s / 60:.0f} min before it runs out and continue after the reset at {resets}. "
        f"Updated {relative_time(quota.fetched_at, now)}.",
        quota.left_s / quota.limit_s if quota.limit_s else 0,
        sub=f"resets in {human_duration(quota.resets_at - now)}",
        action="quota",
    )


def status_bar(
    quota: QuotaSnapshot | None,
    reserve_s: float,
    storage_bytes: int | None,
    storage_limit_bytes: int,
    worker_state: str,
    now: float | None = None,
) -> str:
    pills = []
    if quota is not None:  # unknown quota: no pill rather than a made-up number
        pills.append(quota_pill(quota, reserve_s, now))
    if storage_bytes is not None:
        fill = storage_bytes / storage_limit_bytes
        pills.append(
            stat_pill(
                "Bucket storage",
                f"{human_bytes(storage_bytes)} / {human_bytes(storage_limit_bytes)}",
                "warn" if fill > 0.85 else "",
                "This project's own bucket. Free tier: 5 GB across all your US-region buckets. "
                "Files auto-delete after 30 days.",
                fill,
            )
        )
    pills.append(stat_pill("Worker", worker_state, "live" if worker_state.startswith("Colorizing") else ""))
    return '<div class="mc-stats" data-key="stats-grid">' + "".join(pills) + "</div>"


RETENTION_DAYS = 30  # bucket lifecycle rule: objects are deleted 30 days after upload


def library_list(
    items: list[LibraryItem], urls: dict[str, str | None], now: float | None = None, selected: str | None = None
) -> str:
    """Colored archives currently in the bucket (`JobStore.library`)."""
    now = now or time.time()
    total = sum(i.size for i in items)
    head = (
        '<div class="mc-lib-head"><div><h2 class="mc-panel-title">In the bucket</h2>'
        f'<p class="mc-panel-sub">{len(items)} colored archive{"" if len(items) == 1 else "s"} · '
        f"{human_bytes(total)} · each is deleted automatically {RETENTION_DAYS} days after it was made</p></div>"
        '<button type="button" class="mc-icon-btn" data-job-action="library:-" title="Refresh" '
        'aria-label="Refresh">↻</button></div>'
    )
    if not items:
        empty = "<p><strong>Nothing here yet.</strong></p><p>Finished archives appear here.</p>"
        return head + f'<div class="mc-empty">{empty}</div>'
    rows = []
    for item in items:
        days_left = max(0, RETENTION_DAYS - int((now - item.created) // 86400))
        meta = [human_bytes(item.size), f"made {relative_time(item.created, now)}", f"auto-deletes in {days_left} d"]
        if item.job_status is None:
            meta.append("job record gone")
        elif item.job_status != DONE:
            meta.append("partial: the job isn't finished")
        url = urls.get(item.key)
        download = (
            f'<a class="mc-btn mc-btn-primary" href="{html.escape(url)}" rel="noopener" download>'
            f"Download {html.escape(_ext(item.name))}</a>"
            if url
            else ""
        )
        preview = _button("libview", item.job_id, "Preview")
        delete = _button(
            "libdel",
            item.job_id,
            "Delete",
            kind="danger",
            confirm=f"Delete “{item.name}” and its upload from storage? This can't be undone.",
        )
        rows.append(
            f'<article class="mc-job mc-lib-item{" mc-job-selected" if item.job_id == selected else ""}" '
            f'data-key="lib-{html.escape(item.key)}">'
            f'<header class="mc-job-head"><h3 class="mc-job-name" title="{html.escape(item.name)}">'
            f"{html.escape(item.name)}</h3></header>"
            f'<div class="mc-job-meta">{" · ".join(html.escape(m) for m in meta)}</div>'
            f'<div class="mc-job-actions">{download}{preview}{delete}</div></article>'
        )
    return head + '<div class="mc-jobs">' + "".join(rows) + "</div>"

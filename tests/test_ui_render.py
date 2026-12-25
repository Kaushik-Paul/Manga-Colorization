from main import jobs
from main.jobs import Job, JobOptions
from main.quota import QuotaSnapshot
from main.ui.render import (
    JobView,
    colab_refusal_banner,
    human_bytes,
    human_duration,
    job_card,
    job_list,
    recent_jobs,
    status_bar,
)


def _job(**kw) -> Job:
    base = dict(id="20261126-1-abc", name="[Urakan] Tomo Mama [English].cbz", size_bytes=50_000_000, created=1000.0)
    base.update(kw)
    return Job(options=JobOptions(), **base)


def test_name_shown_exactly_and_escaped():
    html = job_card(JobView(_job()), now=1100)
    assert "[Urakan] Tomo Mama [English].cbz" in html
    evil = job_card(JobView(_job(name='<img src=x onerror="alert(1)">.zip')), now=1100)
    assert "<img" not in evil and "&lt;img" in evil


def test_error_and_message_escaped():
    html = job_card(JobView(_job(status=jobs.FAILED, error="<script>x</script>", message="<b>bad</b>")), now=1100)
    assert "<script>" not in html and "&lt;script&gt;" in html and "<b>bad" not in html


def test_actions_per_status():
    done = job_card(JobView(_job(status=jobs.DONE, to_color=10, done_pages=10), download_url="https://x/y?a=1&b=2"))
    assert 'href="https://x/y?a=1&amp;b=2"' in done and "Download CBZ" in done and "delete:" in done
    running = job_card(JobView(_job(status=jobs.RUNNING, to_color=10, done_pages=4), eta_seconds=90))
    assert "cancel:" in running and "delete:" not in running and "about 1m 30s left" in running
    assert 'aria-valuenow="40"' in running
    failed = job_card(JobView(_job(status=jobs.FAILED, error="boom")))
    assert "retry:" in failed and "Details" in failed


def test_pause_and_download_so_far_actions():
    running = job_card(JobView(_job(status=jobs.RUNNING, to_color=9, done_pages=4)))
    assert ">Pause<" in running and "partial:" not in running
    paused = job_card(JobView(_job(status=jobs.CANCELLED, to_color=9, done_pages=4, message="Paused")))
    assert 'mc-chip-cancelled">Paused<' in paused and "retry:" in paused and ">Download so far<" in paused
    assert "Download CBZ" not in paused
    built = _job(status=jobs.CANCELLED, to_color=9, done_pages=4, partial_pages=4)
    ready = job_card(JobView(built, download_url="https://x/y"))
    assert "Download CBZ (4/9 colored)" in ready and "partial:" not in ready
    later = _job(status=jobs.WAITING_QUOTA, to_color=9, done_pages=8, partial_pages=4)
    stale = job_card(JobView(later, download_url="https://x/y"))
    assert "Download CBZ (4/9 colored)" in stale and ">Update download<" in stale
    nothing = job_card(JobView(_job(status=jobs.WAITING_QUOTA, to_color=9, done_pages=0)))
    assert "partial:" not in nothing


def test_empty_list_and_status_bar():
    assert "No archives yet" in job_list([])
    quota = QuotaSnapshot(limit_s=2400, left_s=1110, resets_at=1_000_000 + 5400, fetched_at=1_000_000 - 30)
    bar = status_bar(quota, 180, 1_500_000_000, 5 * 1024**3, "Idle", now=1_000_000)
    assert "18.5 / 40 min" in bar and "resets in 1h 30m" in bar and "quota:-" in bar
    assert "1.4 GB / 5.0 GB" in bar
    unknown = status_bar(None, 180, None, 5 * 1024**3, "Idle")
    assert "GPU" not in unknown and "Idle" in unknown  # no made-up quota number


def test_formatters():
    assert human_bytes(512) == "512 B" and human_bytes(3 * 1024**2) == "3.0 MB"
    assert human_duration(59) == "59s" and human_duration(61) == "1m 01s" and human_duration(3700) == "1h 01m"


def test_recent_jobs_keeps_active_and_last_week():
    now, day = 100 * 86400.0, 86400.0
    old = now - 30 * day
    keep = [
        _job(id="run", status=jobs.RUNNING, created=old, updated=old),  # active jobs always show
        _job(id="wait", status=jobs.WAITING_QUOTA, created=old, updated=old),
        _job(id="queue", status=jobs.QUEUED, created=old, updated=old),
        _job(id="done", status=jobs.DONE, created=old, updated=now - day, finished=now - 6 * day),
        _job(id="paused", status=jobs.CANCELLED, created=old, updated=now - 2 * day),
    ]
    drop = [
        _job(id="done-old", status=jobs.DONE, created=old, updated=old, finished=now - 8 * day),
        _job(id="failed-old", status=jobs.FAILED, created=old, updated=now - 9 * day),
    ]
    assert [j.id for j in recent_jobs(keep + drop, now)] == [j.id for j in keep]


def test_job_list_points_to_library_when_older_hidden():
    assert "Older archives are in the Library tab (3)" in job_list([JobView(_job())], hidden=3)
    assert "Library tab" not in job_list([JobView(_job())])
    empty = job_list([], hidden=2)
    assert "Nothing in the last 7 days" in empty and "No archives yet" not in empty


def test_colab_refusal_banner_renders_and_escapes():
    assert colab_refusal_banner(None) == ""
    assert colab_refusal_banner({}) == ""

    banner = colab_refusal_banner(
        {
            "timestamp": "2026-12-25T13:00:00Z",
            "source": "translator",
            "status_code": 503,
            "reason": "HTTP 503 <script>x</script>",
        },
        now=1798203900.0,
    )
    assert "mc-banner-danger" in banner
    assert 'data-key="colab-refusal-banner"' in banner
    assert "Tripped by translator" in banner
    assert "HTTP 503" in banner
    assert "2026-12-25 13:00 UTC" in banner
    assert "https://colab.research.google.com" in banner
    assert 'data-job-action="colab_reset:-"' in banner
    assert "Reset Colab Lock" in banner
    assert "<script>" not in banner and "&lt;script&gt;" in banner

    # Also accepts numeric epoch timestamps
    banner_num = colab_refusal_banner(
        {"timestamp": 1798203600.0, "source": "colorizer", "status_code": 403, "reason": "Forbidden"},
        now=1798203660.0,
    )
    assert "2026-12-25 13:00 UTC" in banner_num and "1 min ago" in banner_num


def test_job_card_shows_colab_paused_notice_on_queued_and_waiting_only():
    queued = job_card(JobView(_job(status=jobs.QUEUED), colab_paused=True))
    assert "Colab paused after refusal — check Colab in browser" in queued

    waiting = job_card(JobView(_job(status=jobs.WAITING_QUOTA, wait_until=2000.0), colab_paused=True), now=1500.0)
    assert "Colab paused after refusal — check Colab in browser" in waiting

    # Already in job.message -> don't duplicate
    already = job_card(
        JobView(
            _job(status=jobs.WAITING_QUOTA, message="Colab paused after refusal — check Colab in browser"),
            colab_paused=True,
        )
    )
    assert already.count("Colab paused after refusal") == 1

    # Finished jobs don't get the paused notice
    done = job_card(JobView(_job(status=jobs.DONE, to_color=5, done_pages=5), colab_paused=True))
    assert "Colab paused after refusal" not in done

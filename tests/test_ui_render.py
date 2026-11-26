from main import jobs
from main.jobs import Job, JobOptions
from main.quota import QuotaSnapshot
from main.ui.render import JobView, human_bytes, human_duration, job_card, job_list, status_bar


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

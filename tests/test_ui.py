"""The Gradio frontend (main/ui) with folder storage and a fake GPU: page build and handlers."""

import shutil

import gradio as gr
import pytest

from main import auth, ui
from main.jobs import Budget, JobOptions, JobStore, Worker
from main.quota import HubQuota
from main.storage import LocalStorage
from main.ui.handlers import SIGNED_OUT, CallTimes, Handlers
from tests.test_jobs import FakeGpu, make_archive


@pytest.fixture
def services(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "pw")
    storage = LocalStorage(tmp_path / "bucket")
    store = JobStore(storage)
    worker = Worker(store, FakeGpu(), tmp_path / "work")  # never started
    quota = HubQuota(None, 180, fallback=Budget(storage, 2400))
    return ui.Services(storage, store, worker, quota, 180, CallTimes())


def test_build_ui_registers_extra_apis(services):
    def register():
        gr.Button().click(lambda: None, api_name="internal_probe")

    demo = ui.build_ui(services, register_apis=register)
    assert isinstance(demo, gr.Blocks)
    assert "internal_probe" in {fn.api_name for fn in demo.fns.values()}


def test_handlers_need_a_session(services, tmp_path):
    h = Handlers(services)
    assert h.restore("forged")[-1] == SIGNED_OUT
    with pytest.raises(gr.Error):
        h.start([(str(make_archive(tmp_path / "a.zip")), "a.cbz")], "Subtle", True, False, "forged")
    with pytest.raises(gr.Error):
        h.job_action("delete:x:1", None, None)
    assert services.store.list() == []


def test_start_queues_under_the_original_name(services, tmp_path):
    h = Handlers(services)
    token = auth.issue_session()
    upload = make_archive(tmp_path / "upload.zip")
    h.start([(str(upload), "[Group] Title [EN].cbz")], "Medium", False, False, token)
    (job,) = services.store.list()
    assert job.name == "[Group] Title [EN].cbz"
    assert job.options.color_preset == "medium" and not job.options.background_variety
    assert not upload.exists()  # removed from Gradio's cache
    jobs_html, _, sig = h.refresh(token, None, "")
    assert "[Group] Title [EN].cbz" in jobs_html
    assert h.refresh(token, None, sig)[2] == sig  # unchanged page: no re-render


def test_call_times_keep_the_recent_calls():
    class J:
        id = "j"

    times = CallTimes(keep=3)
    for _ in range(5):
        times.record(J())
    assert len(times.get("j")) == 3 and times.get("other") == []


def _finished_job(services, tmp_path, name="[Group] Title [EN].cbz"):
    job = services.store.create(make_archive(tmp_path / "upload.zip"), name, JobOptions())
    services.worker.run_job(job.id)
    return services.store.get(job.id)


def test_library_preview_of_a_finished_archive(services, tmp_path):
    h = Handlers(services)
    token = auth.issue_session()
    job = _finished_job(services, tmp_path)
    shutil.rmtree(services.worker.workspace(job.id))  # as after a restart: only the bucket is left
    assert "libview:" + job.id in h.render_library(token)
    selected, view, items, slider, title = h.job_action(f"libview:{job.id}:1", token, None)
    assert selected == job.id and view["visible"]
    assert len(items) == 9 and slider is not None  # the 9 gray pages, not the colored cover
    assert "[Group] Title [EN].cbz" in title
    assert "mc-job-selected" in h.render_library(token, selected)
    assert h.select_page(selected, token, gr.SelectData(None, {"index": 3, "value": None})) is not None


def test_library_preview_without_a_job_record(services, tmp_path):
    h = Handlers(services)
    token = auth.issue_session()
    job = _finished_job(services, tmp_path)
    shutil.rmtree(services.worker.workspace(job.id))
    services.storage.delete_prefix(f"colorization/jobs/{job.id}/")  # job record and checkpoints
    services.store = JobStore(services.storage)  # a fresh process: only the files are left
    services.store.load()
    h = Handlers(services)
    assert services.store.get(job.id) is None and services.store.library()[0].job_status is None
    _, view, items, _, _ = h.job_action(f"libview:{job.id}:1", token, None)
    assert view["visible"] and len(items) == 9


def test_library_preview_of_a_gone_archive_warns(services, tmp_path):
    h = Handlers(services)
    token = auth.issue_session()
    with pytest.warns(UserWarning):
        result = h.job_action("libview:20261126-103908-f116bc:1", token, "previous")
    assert result[0] == "previous"

"""The Gradio frontend (main/ui) with folder storage and a fake GPU: page build and handlers."""

import shutil

import gradio as gr
import pytest
from gradio.data_classes import FileData, ListFiles

from main import auth, ui
from main.colab import ColabRefusalBreaker
from main.jobs import WAITING_QUOTA, Budget, JobOptions, JobStore, Worker
from main.quota import HubQuota
from main.storage import LocalStorage, colored_name, content_disposition
from main.ui.handlers import SIGNED_OUT, CallTimes, Handlers, keep_original_name
from tests.test_jobs import FakeGpu, make_archive


@pytest.fixture
def services(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "pw")
    storage = LocalStorage(tmp_path / "bucket")
    store = JobStore(storage)
    worker = Worker(store, FakeGpu(), tmp_path / "work")  # never started
    quota = HubQuota(None, 180, fallback=Budget(storage, 2400))
    breaker = ColabRefusalBreaker(storage=storage)
    return ui.Services(storage, store, worker, quota, 180, CallTimes(), colab_breaker=breaker)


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
    cleared, info, receipt = h.start([(str(upload), "[Group] Title [EN].cbz")], "Medium", False, False, token)
    assert cleared is None and info["visible"] is False
    (job,) = services.store.list()
    assert job.name == "[Group] Title [EN].cbz"
    assert job.options.color_preset == "medium" and not job.options.background_variety
    assert not upload.exists()  # removed from Gradio's cache
    assert receipt == {
        "schema_version": 1,
        "accepted": [
            {
                "index": 0,
                "status": "accepted",
                "name": "[Group] Title [EN].cbz",
                "download_name": "[Group] Title [EN] (colored).cbz",
                "job_id": job.id,
            }
        ],
        "rejected": [],
        "results": [
            {
                "index": 0,
                "status": "accepted",
                "name": "[Group] Title [EN].cbz",
                "download_name": "[Group] Title [EN] (colored).cbz",
                "job_id": job.id,
            }
        ],
    }
    jobs_html, _, sig = h.refresh(token, None, "")
    assert "[Group] Title [EN].cbz" in jobs_html
    assert f'data-key="job-{job.id}"' in jobs_html
    assert h.refresh(token, None, sig)[2] == sig  # unchanged page: no re-render


def _cached_archive(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    return make_archive(path, **kw)


def test_keep_original_name_single_batch_missing_and_unsafe(tmp_path):
    multi = keep_original_name(gr.File(file_count="multiple", file_types=[".zip", ".cbz"], type="filepath"))
    single = keep_original_name(gr.File(file_count="single", file_types=[".zip", ".cbz"], type="filepath"))

    p1 = _cached_archive(tmp_path / "h1" / "5BStudio5D20Title.zip")
    p2 = _cached_archive(tmp_path / "h2" / "5BStudio5D20Title.zip")
    p3 = _cached_archive(tmp_path / "h3" / "plain.cbz")

    assert multi.preprocess(None) is None
    assert multi.preprocess(FileData(path=str(p1), orig_name="[Studio] Title.zip")) == [
        (str(p1), "[Studio] Title.zip")
    ]
    assert single.preprocess(FileData(path=str(p1), orig_name="[Studio] Title.zip")) == [
        (str(p1), "[Studio] Title.zip")
    ]
    assert single.preprocess(
        ListFiles(
            root=[
                FileData(path=str(p1), orig_name="[Studio] First.zip"),
                FileData(path=str(p2), orig_name="[Studio] Second.zip"),
            ]
        )
    ) == [(str(p1), "[Studio] First.zip")]

    # Batch preserves exact per-item pairing, does not fall back to cache basename, and does not strip paths.
    batch = multi.preprocess(
        ListFiles(
            root=[
                FileData(path=str(p1), orig_name="[Studio] 日本語 — A’s & B 100%20.zip"),
                FileData(path=str(p2), orig_name=None),
                FileData(path=str(p3), orig_name="../escape/chapter.cbz"),
            ]
        )
    )
    assert batch == [
        (str(p1), "[Studio] 日本語 — A’s & B 100%20.zip"),
        (str(p2), None),
        (str(p3), "../escape/chapter.cbz"),
    ]


@pytest.mark.parametrize(
    ("orig_name", "cache_name", "expected_download"),
    [
        (
            "[Studio] 日本語 — A’s & B 100%20.zip",
            "5BStudio5D20A_s_B_10020.zip",
            "[Studio] 日本語 — A’s & B 100%20 (colored).zip",
        ),
        (
            "[Studio] 日本語 — A’s & B 100%20.cbz",
            "5BStudio5D20A_s_B_10020.cbz",
            "[Studio] 日本語 — A’s & B 100%20 (colored).cbz",
        ),
    ],
)
def test_special_filename_end_to_end_queue_library_and_download(
    services, tmp_path, monkeypatch, orig_name, cache_name, expected_download
):
    from urllib.parse import unquote

    uploads = keep_original_name(gr.File(file_count="multiple", file_types=[".zip", ".cbz"], type="filepath"))
    h = Handlers(services)
    token = auth.issue_session()
    cached = _cached_archive(tmp_path / "cache" / cache_name)

    pairs = uploads.preprocess(ListFiles(root=[FileData(path=str(cached), orig_name=orig_name)]))
    desc = h.describe_uploads(pairs, token)
    assert desc["visible"] is True
    assert "&amp;" in desc["value"] and "100%20" in desc["value"]

    _, _, receipt = h.start(pairs, "Subtle", False, False, token)
    assert len(receipt["accepted"]) == 1 and receipt["rejected"] == []
    job_id = receipt["accepted"][0]["job_id"]
    assert receipt["accepted"][0]["name"] == orig_name
    assert receipt["accepted"][0]["download_name"] == expected_download

    # Queue card title, HTML escaping (& -> &amp;), and data-key preserved verbatim (no %20 decoding).
    jobs_html, _, _ = h.refresh(token, None, "")
    escaped_name = "[Studio] 日本語 — A’s &amp; B 100%20" + orig_name[-4:]
    assert f'data-key="job-{job_id}"' in jobs_html
    assert f'<h3 class="mc-job-name" title="{escaped_name}">{escaped_name}</h3>' in jobs_html
    assert "100%20" in jobs_html and "100 " not in jobs_html

    # Run job and verify library + download name + RFC 5987 Content-Disposition.
    services.worker.run_job(job_id)
    signed_calls = []
    orig_download_url = services.storage.download_url

    def spy_download_url(key, file_name, ttl):
        signed_calls.append((key, file_name))
        return orig_download_url(key, file_name, ttl)

    monkeypatch.setattr(services.storage, "download_url", spy_download_url)
    lib_html = h.render_library(token)
    assert f'<h3 class="mc-job-name" title="{escaped_name}">{escaped_name}</h3>' in lib_html
    assert signed_calls == [(f"colorization/colored/{job_id}/{orig_name}", expected_download)]

    signed_calls.clear()
    services.store.download_url(job_id)
    assert signed_calls == [(f"colorization/colored/{job_id}/{orig_name}", expected_download)]
    header = content_disposition(expected_download)
    assert unquote(header.split("filename*=UTF-8''", 1)[1]) == expected_download
    assert colored_name(orig_name) == expected_download


def test_two_names_sharing_cache_basename_and_shared_cache_path(services, tmp_path):
    uploads = keep_original_name(gr.File(file_count="multiple", file_types=[".zip", ".cbz"], type="filepath"))
    h = Handlers(services)
    token = auth.issue_session()

    # Two distinct files in different hash dirs with the exact same sanitized cache basename.
    p1 = _cached_archive(tmp_path / "hash1" / "Studio.zip", n_gray=2)
    p2 = _cached_archive(tmp_path / "hash2" / "Studio.zip", n_gray=5)
    pairs = uploads.preprocess(
        ListFiles(
            root=[
                FileData(path=str(p1), orig_name="[Studio] First.zip"),
                FileData(path=str(p2), orig_name="(Studio) Second.zip"),
            ]
        )
    )
    _, _, receipt = h.start(pairs, "Subtle", False, False, token)
    assert len(receipt["accepted"]) == 2 and receipt["rejected"] == []
    id1, id2 = receipt["accepted"][0]["job_id"], receipt["accepted"][1]["job_id"]
    assert id1 != id2
    j1, j2 = services.store.get(id1), services.store.get(id2)
    assert (j1.name, j1.total_pages) == ("[Studio] First.zip", 3)
    assert (j2.name, j2.total_pages) == ("(Studio) Second.zip", 6)
    assert not p1.exists() and not p2.exists()

    # Two batch entries pointing at the exact same cache path (Gradio content-hash deduplication).
    shared = _cached_archive(tmp_path / "samehash" / "5BStudio5D20Copy.cbz", n_gray=1)
    pairs_shared = uploads.preprocess(
        ListFiles(
            root=[
                FileData(path=str(shared), orig_name="[Studio] Copy A.cbz"),
                FileData(path=str(shared), orig_name="[Studio] Copy B.cbz"),
            ]
        )
    )
    _, _, receipt2 = h.start(pairs_shared, "Subtle", False, False, token)
    assert [e["name"] for e in receipt2["accepted"]] == ["[Studio] Copy A.cbz", "[Studio] Copy B.cbz"]
    assert receipt2["rejected"] == []
    assert not shared.exists()


def test_missing_metadata_encoded_cache_and_partial_batch_rejection(services, tmp_path):
    uploads = keep_original_name(gr.File(file_count="multiple", file_types=[".zip", ".cbz"], type="filepath"))
    h = Handlers(services)
    token = auth.issue_session()

    good_zip = _cached_archive(tmp_path / "h1" / "5BStudio5D20Good.zip", n_gray=2)
    missing_meta = _cached_archive(tmp_path / "h2" / "5BStudio5D20Lost.zip", n_gray=2)
    blank_meta = _cached_archive(tmp_path / "h3" / "5BStudio5D20Blank.cbz", n_gray=2)
    unsafe_slash = _cached_archive(tmp_path / "h4" / "evil.zip", n_gray=2)
    unsafe_backslash = _cached_archive(tmp_path / "h5" / "evil2.cbz", n_gray=2)
    corrupt_zip = tmp_path / "h6" / "broken.zip"
    corrupt_zip.parent.mkdir(parents=True, exist_ok=True)
    corrupt_zip.write_bytes(b"not a zip")
    good_cbz = _cached_archive(tmp_path / "h7" / "encoded_cache.cbz", n_gray=3)

    pairs = uploads.preprocess(
        ListFiles(
            root=[
                FileData(path=str(good_zip), orig_name="[Studio] Good 100%20.zip"),
                FileData(path=str(missing_meta), orig_name=None),
                FileData(path=str(blank_meta), orig_name="   "),
                FileData(path=str(unsafe_slash), orig_name="../dir/evil.zip"),
                FileData(path=str(unsafe_backslash), orig_name="dir\\evil2.cbz"),
                FileData(path=str(corrupt_zip), orig_name="Broken.zip"),
                FileData(path=str(good_cbz), orig_name="5BStudio5D20Literal.cbz"),
            ]
        )
    )

    desc = h.describe_uploads(pairs, token)
    assert "Upload #2" in desc["value"] and "Missing original filename metadata" in desc["value"]
    assert "path separators" in desc["value"]

    with pytest.warns(UserWarning):
        _, _, receipt = h.start(pairs, "Subtle", False, False, token)

    assert receipt["schema_version"] == 1
    assert len(receipt["results"]) == 7
    assert [r["index"] for r in receipt["accepted"]] == [0, 6]
    assert [r["name"] for r in receipt["accepted"]] == [
        "[Studio] Good 100%20.zip",
        "5BStudio5D20Literal.cbz",  # never inferred/decoded
    ]
    assert [r["index"] for r in receipt["rejected"]] == [1, 2, 3, 4, 5]
    by_idx = {r["index"]: r for r in receipt["results"]}
    assert by_idx[1]["name"] is None and "orig_name" in by_idx[1]["reason"]
    assert by_idx[2]["name"] is None and "orig_name" in by_idx[2]["reason"]
    assert by_idx[3]["name"] == "../dir/evil.zip" and "path separators" in by_idx[3]["reason"]
    assert by_idx[4]["name"] == "dir\\evil2.cbz" and "path separators" in by_idx[4]["reason"]
    assert by_idx[5]["name"] == "Broken.zip" and "not a valid ZIP/CBZ" in by_idx[5]["reason"]

    # Only the two valid archives were queued; all cache files were cleaned up.
    queued_names = {j.name for j in services.store.list()}
    assert queued_names == {"[Studio] Good 100%20.zip", "5BStudio5D20Literal.cbz"}
    for p in (good_zip, missing_meta, blank_meta, unsafe_slash, unsafe_backslash, corrupt_zip, good_cbz):
        assert not p.exists()


def test_start_api_backward_compatibility_and_html_escaping(services, tmp_path):
    demo = ui.build_ui(services)
    info = demo.get_api_info()
    start_ep = info["named_endpoints"]["/start"]
    assert [p["component"] for p in start_ep["parameters"]] == ["File", "Radio", "Checkbox", "Checkbox", "Browserstate"]
    assert [r["component"] for r in start_ep["returns"]] == ["File", "Markdown", "Json"]
    assert "/refresh" in info["named_endpoints"]

    # Exercise the wired Gradio start function directly through its File preprocess -> start -> JSON receipt.
    start_fn = next(fn for fn in demo.fns.values() if fn.api_name == "start")
    uploads_comp = start_fn.inputs[0]
    token = auth.issue_session()
    cached = _cached_archive(tmp_path / "wired" / "5BStudio5D20Wired.cbz")
    preprocessed = uploads_comp.preprocess(
        ListFiles(root=[FileData(path=str(cached), orig_name="[Studio] Wired 100%20.cbz")])
    )
    cleared, info_upd, wired_receipt = start_fn.fn(preprocessed, "Subtle", False, False, token)
    assert cleared is None and info_upd["visible"] is False
    assert wired_receipt["accepted"][0]["name"] == "[Studio] Wired 100%20.cbz"
    assert wired_receipt["accepted"][0]["download_name"] == "[Studio] Wired 100%20 (colored).cbz"
    assert wired_receipt["accepted"][0]["job_id"] == services.store.list()[0].id

    h = Handlers(services)
    evil_name = '<img src=x onerror="alert(1)"> & [Studio].cbz'
    upload = make_archive(tmp_path / "evil.cbz")
    desc = h.describe_uploads([(str(upload), evil_name)], token)
    assert "<img" not in desc["value"] and "&lt;img" in desc["value"]
    _, _, receipt = h.start([(str(upload), evil_name)], "Subtle", False, False, token)
    job_id = receipt["accepted"][0]["job_id"]
    jobs_html, _, _ = h.refresh(token, None, "")
    assert "<img" not in jobs_html and "&lt;img" in jobs_html
    assert f'data-key="job-{job_id}"' in jobs_html
    services.worker.run_job(job_id)
    lib_html = h.render_library(token)
    assert "<img" not in lib_html and "&lt;img" in lib_html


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


def test_colab_refusal_banner_and_authenticated_reset(services, tmp_path):
    h = Handlers(services)
    token = auth.issue_session()
    job = services.store.create(make_archive(tmp_path / "a.zip"), "chapter.cbz", JobOptions())
    services.store.update(job.id, persist=True, status=WAITING_QUOTA, wait_until=9_999_999_999.0)

    # Absent lock: no banner, no paused status message.
    jobs_html, stats_html, _ = h.refresh(token, None, "")
    assert "colab-refusal-banner" not in stats_html
    assert "Colab paused after refusal" not in jobs_html

    # Trip breaker: banner appears and queued/waiting jobs show paused status.
    services.colab_breaker.write(503, "DENYLISTED", source="translator")
    jobs_html, stats_html, _ = h.refresh(token, None, "")
    assert "colab-refusal-banner" in stats_html
    assert "Tripped by translator" in stats_html
    assert "HTTP 503" in stats_html
    assert "https://colab.research.google.com" in stats_html
    assert "Reset Colab Lock" in stats_html
    assert "Colab paused after refusal — check Colab in browser" in jobs_html

    # Unauthenticated reset is rejected and leaves lock intact.
    with pytest.raises(gr.Error):
        h.job_action("colab_reset:-:1", "forged", None)
    assert services.colab_breaker.check(force=True) is not None

    # Authenticated reset deletes lock, wakes WAITING_QUOTA jobs, and hides banner.
    h.job_action("colab_reset:-:2", token, None)
    assert services.colab_breaker.check(force=True) is None
    resumed = services.store.get(job.id)
    assert resumed.status == "queued" and resumed.wait_until is None

    jobs_html, stats_html, _ = h.refresh(token, None, "")
    assert "colab-refusal-banner" not in stats_html
    assert "Colab paused after refusal" not in jobs_html

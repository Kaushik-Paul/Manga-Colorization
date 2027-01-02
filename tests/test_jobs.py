"""Job engine tests with a fake GPU (no model) and folder storage."""

import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from main import jobs
from main.jobs import Budget, GpuResult, JobOptions, JobStore, Worker, quota_retry_after
from main.storage import LocalStorage, colored_name

NAME = "[Urakan] Tomo Mama Ijiri - Playing With Yuuko Mama [English].cbz"


def _png(color: tuple[int, int, int], size=(120, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _jpg(gray: int) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (120, 160), gray).save(buf, "JPEG")
    return buf.getvalue()


def make_archive(path, n_gray=9, extra=True):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Chapter 1/1.png", _png((200, 40, 40)))  # colored cover
        for i in range(2, n_gray + 2):
            zf.writestr(f"Chapter 1/{i}.jpg", _jpg(100 + i))
        if extra:
            zf.writestr("ComicInfo.xml", "<ComicInfo/>")
    return path


class FakeGpu:
    def __init__(self, fail_times=0, quota_error=None):
        self.calls = []
        self.fail_times = fail_times
        self.quota_error = quota_error

    def colorize(self, pages, references, chain, options, skin=(), hints=None):
        self.calls.append(
            {"pages": len(pages), "refs": len(references), "chain": len(chain), "skin": len(skin), "hints": hints}
        )
        if self.quota_error:
            raise RuntimeError(self.quota_error)
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("transient")
        return GpuResult(images=[Image.new("RGB", p.size, (30, 90, 200)) for p in pages], gpu_seconds=3.0)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.time, "sleep", lambda s: None)
    storage = LocalStorage(tmp_path / "bucket")
    store = JobStore(storage)
    return storage, store, tmp_path


def run_all(store, gpu, tmp_path, **kw):
    worker = Worker(store, gpu, tmp_path / "work", chunk_size=4, **kw)
    while (job := store.next_runnable()) is not None:
        worker.run_job(job.id)
    return worker


def test_full_job_keeps_name_entries_and_order(env, monkeypatch):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip"), NAME, JobOptions(chain=True))
    assert storage.list(f"colorization/raw/{job.id}/") == [f"colorization/raw/{job.id}/{NAME}"]
    gpu = FakeGpu()
    run_all(store, gpu, tmp)
    done = store.get(job.id)
    assert done.status == jobs.DONE, done.message
    assert (done.total_pages, done.color_pages, done.to_color, done.done_pages) == (10, 1, 9, 9)
    assert [c["pages"] for c in gpu.calls] == [4, 4, 1]
    assert [c["chain"] for c in gpu.calls] == [0, 4, 4]  # previous call's pages
    assert all(c["refs"] == 1 for c in gpu.calls)  # the colored cover

    out = tmp / "out.zip"
    storage.download_file(f"colorization/colored/{job.id}/{NAME}", out)
    with zipfile.ZipFile(tmp / "upload.zip") as a, zipfile.ZipFile(out) as b:
        assert [i.filename for i in a.infolist()] == [i.filename for i in b.infolist()]
        assert b.read("Chapter 1/1.png") == a.read("Chapter 1/1.png")  # color page untouched
        assert b.read("ComicInfo.xml") == b"<ComicInfo/>"
        page = Image.open(io.BytesIO(b.read("Chapter 1/5.jpg")))
        assert page.format == "JPEG" and page.size == (120, 160)
        r, g, bl = page.convert("RGB").getpixel((60, 80))
        assert bl > r  # got the model's color
    assert storage.list(f"colorization/jobs/{job.id}/chunks/") == []  # checkpoints cleaned up
    assert store.download_url(job.id).startswith("file://")
    saved_as = []
    monkeypatch.setattr(storage, "download_url", lambda key, name, ttl: saved_as.append((key, name)) or "url")
    store.download_url(job.id)
    assert saved_as == [(f"colorization/colored/{job.id}/{NAME}", colored_name(NAME))]


def test_resume_skips_finished_calls(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip"), NAME, JobOptions(chain=True))
    worker = Worker(store, FakeGpu(), tmp / "work", chunk_size=4)
    # Simulate a crash after the first call: run, then remove the later checkpoints + local state.
    worker.run_job(job.id)
    assert store.get(job.id).status == jobs.DONE
    store.update(job.id, persist=True, status=jobs.RUNNING)  # pretend it was mid-run
    # Re-create a partial state: only chunk 0 in storage, nothing local.
    storage.write_bytes(f"colorization/jobs/{job.id}/chunks/00000.zip", _chunk_zip(worker, job))
    import shutil

    shutil.rmtree(tmp / "work")
    fresh = JobStore(storage)
    fresh.load()
    assert fresh.get(job.id).status == jobs.QUEUED  # running jobs resume after restart
    gpu = FakeGpu()
    run_all(fresh, gpu, tmp)
    assert [c["pages"] for c in gpu.calls] == [4, 1]  # chunk 0 not recomputed
    assert gpu.calls[0]["chain"] == 4  # chain restored from the checkpoint
    assert fresh.get(job.id).status == jobs.DONE


def test_resume_after_call_size_change_colors_every_page(env):
    """Checkpoints made with 4 pages per call stay valid when the worker now makes 16-page calls."""
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=9), NAME, JobOptions())
    budget = Budget(storage, limit_seconds=4, per_call_overhead=0)  # one 3 s call; a second (2 s est.) no longer fits
    small = Worker(
        store, FakeGpu(), tmp / "work", chunk_size=4, budget=budget, call_base_seconds=2, call_page_seconds=0
    )
    small.run_job(job.id)
    assert store.get(job.id).done_pages == 4
    store.update(job.id, persist=True, status=jobs.QUEUED, wait_until=None)
    gpu = FakeGpu()
    Worker(store, gpu, tmp / "work", chunk_size=16).run_job(job.id)
    assert [c["pages"] for c in gpu.calls] == [5]  # only the 5 unfinished pages
    assert store.get(job.id).status == jobs.DONE

    out = tmp / "out.zip"
    storage.download_file(f"colorization/colored/{job.id}/{NAME}", out)
    with zipfile.ZipFile(out) as zf:
        for i in range(2, 11):
            r, g, b = Image.open(io.BytesIO(zf.read(f"Chapter 1/{i}.jpg"))).convert("RGB").getpixel((60, 80))
            assert b > r, f"page {i} was left uncolored"


def _chunk_zip(worker, job):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(2, 6):
            zf.writestr(f"{i:05d}.jpg", _jpg(50))
    return buf.getvalue()


def test_transient_errors_retry_then_stop_job_and_pause_queue(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=2), NAME, JobOptions())
    run_all(store, FakeGpu(fail_times=2), tmp)
    assert store.get(job.id).status == jobs.DONE
    assert store.get(job.id).failed_pages == []

    # Chunk 0 succeeds (4 pages checkpointed), chunk 1 fails all 3 retries: stops job without
    # storing an uncolored archive, preserves chunk 0, and pauses queued jobs behind it.
    class FailSecondChunkGpu(FakeGpu):
        def __init__(self) -> None:
            super().__init__()
            self.succeeded = 0

        def colorize(self, pages, references, chain, options, skin=(), hints=None):
            if self.succeeded >= 1:
                raise RuntimeError("backend broke")
            res = super().colorize(pages, references, chain, options, skin=skin, hints=hints)
            self.succeeded += 1
            return res

    job2 = store.create(make_archive(tmp / "upload2.zip", n_gray=6), "b.zip", JobOptions())
    job3 = store.create(make_archive(tmp / "upload3.zip", n_gray=2), "c.zip", JobOptions())
    gpu_broken = FailSecondChunkGpu()
    run_all(store, gpu_broken, tmp)

    stopped = store.get(job2.id)
    assert stopped.status == jobs.FAILED
    assert stopped.done_pages == 4  # chunk 0 kept, chunk 1 NOT saved uncolored
    assert stopped.failed_pages == []
    assert "backend broke" in (stopped.error or "")
    assert storage.read_bytes(store.layout.colored(job2.id, "b.zip")) is None
    assert store.get(job3.id).status == jobs.CANCELLED  # queued job paused instead of cascade-failing

    # After fixing the issue, Resume picks up right from chunk 1 and finishes with all pages colored.
    gpu_fixed = FakeGpu()
    store.retry(job2.id)
    store.retry(job3.id)
    run_all(store, gpu_fixed, tmp)
    assert store.get(job2.id).status == jobs.DONE
    assert store.get(job3.id).status == jobs.DONE
    assert [c["pages"] for c in gpu_fixed.calls] == [2, 2]  # only remaining chunk of job2 + job3


def test_quota_error_waits(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=2), NAME, JobOptions())
    msg = "You have exceeded your Pro ZeroGPU quota (30s requested vs. 2s left). Try again in 3:20:05"
    worker = Worker(store, FakeGpu(quota_error=msg), tmp / "work")
    worker.run_job(job.id)
    waiting = store.get(job.id)
    assert waiting.status == jobs.WAITING_QUOTA
    assert 3 * 3600 + 20 * 60 < waiting.wait_until - waiting.updated < 3 * 3600 + 21 * 60 + 5
    assert store.next_runnable() is None
    assert store.next_runnable(now=waiting.wait_until + 1).id == job.id


def test_budget_guard(env):
    storage, store, tmp = env
    budget = Budget(storage, limit_seconds=10, per_call_overhead=0)
    job = store.create(make_archive(tmp / "upload.zip", n_gray=16), NAME, JobOptions())
    worker = Worker(store, FakeGpu(), tmp / "work", budget=budget, call_base_seconds=3, call_page_seconds=0)
    worker.run_job(job.id)
    waiting = store.get(job.id)
    assert waiting.status == jobs.WAITING_QUOTA and waiting.done_pages == 12  # 3 calls fit (9 s), the 4th not
    assert "reserve" in waiting.message
    assert Budget(storage, 10).used() == pytest.approx(9)  # persisted


def test_budget_guard_sizes_the_last_short_call(env):
    """A full call wouldn't fit, but the last call has 1 page and does: finish instead of waiting a day."""
    storage, store, tmp = env
    budget = Budget(storage, limit_seconds=9, per_call_overhead=0)  # a 4-page estimate (5 s) would not fit after 6 s
    job = store.create(make_archive(tmp / "upload.zip", n_gray=9), NAME, JobOptions())  # calls of 4, 4, 1
    worker = Worker(store, FakeGpu(), tmp / "work", budget=budget, call_base_seconds=1, call_page_seconds=1)
    worker.run_job(job.id)
    assert store.get(job.id).status == jobs.DONE


def test_budget_wait_math(tmp_path):
    b = Budget(LocalStorage(tmp_path), limit_seconds=10, per_call_overhead=0)
    b.record(6, now=0)
    b.record(4, now=100)
    assert b.wait_needed(3, now=200) == pytest.approx(86400 - 200 + 1)
    assert b.wait_needed(0, now=200) == 0


def test_chain_off_by_default(env):
    storage, store, tmp = env
    store.create(make_archive(tmp / "upload.zip"), NAME, JobOptions())
    gpu = FakeGpu()
    run_all(store, gpu, tmp)
    assert [c["chain"] for c in gpu.calls] == [0, 0, 0]


def test_rejects_bad_uploads(env):
    storage, store, tmp = env
    bad = tmp / "x.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        store.create(bad, "x.zip", JobOptions())
    with pytest.raises(ValueError):
        store.create(make_archive(tmp / "ok.zip"), "notes.txt", JobOptions())
    empty = tmp / "empty.zip"
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("readme.txt", "hi")
    with pytest.raises(ValueError):
        store.create(empty, "empty.zip", JobOptions())


def test_all_color_archive_fails_cleanly(env):
    storage, store, tmp = env
    path = tmp / "color.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("1.png", _png((200, 40, 40)))
    job = store.create(path, "color.zip", JobOptions())
    run_all(store, FakeGpu(), tmp)
    assert store.get(job.id).status == jobs.FAILED
    assert "already in color" in store.get(job.id).message


def test_cancel_and_retry(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip"), NAME, JobOptions())
    store.cancel(job.id)
    assert store.get(job.id).status == jobs.CANCELLED
    store.retry(job.id)
    assert store.get(job.id).status == jobs.QUEUED
    run_all(store, FakeGpu(), tmp)
    assert store.get(job.id).status == jobs.DONE
    store.delete(job.id)
    assert store.get(job.id) is None
    assert storage.list(f"colorization/raw/{job.id}/") == []


class PausingGpu(FakeGpu):
    """Presses Pause while its first call is running."""

    def __init__(self, store, job_id):
        super().__init__()
        self.store, self.job_id = store, job_id

    def colorize(self, pages, references, chain, options, skin=(), hints=None):
        if not self.calls:
            self.store.cancel(self.job_id)
        return super().colorize(pages, references, chain, options, skin, hints)


def test_pause_download_so_far_then_resume(env):
    storage, store, tmp = env
    upload = make_archive(tmp / "upload.zip")  # cover + 9 grayscale pages + ComicInfo.xml
    job = store.create(upload, NAME, JobOptions())
    worker = Worker(store, PausingGpu(store, job.id), tmp / "work", chunk_size=4)
    worker.run_job(job.id)
    paused = store.get(job.id)
    assert paused.status == jobs.CANCELLED and paused.done_pages == 4  # the call in flight was kept
    assert store.download_url(job.id) is None  # nothing built yet

    partial = worker.package_partial(job.id)
    assert partial.partial_pages == 4 and partial.status == jobs.CANCELLED
    assert store.download_url(job.id)
    out = tmp / "partial.zip"
    storage.download_file(f"colorization/colored/{job.id}/{NAME}", out)
    with zipfile.ZipFile(upload) as a, zipfile.ZipFile(out) as b:
        assert [i.filename for i in a.infolist()] == [i.filename for i in b.infolist()]  # nothing missing
        for i in range(2, 6):  # finished: colored
            r, g, bl = Image.open(io.BytesIO(b.read(f"Chapter 1/{i}.jpg"))).convert("RGB").getpixel((60, 80))
            assert bl > r
        for i in range(6, 11):  # not finished: the original page, byte for byte
            assert b.read(f"Chapter 1/{i}.jpg") == a.read(f"Chapter 1/{i}.jpg")
        assert b.read("ComicInfo.xml") == b"<ComicInfo/>"

    store.retry(job.id)
    gpu = FakeGpu()
    Worker(store, gpu, tmp / "work", chunk_size=4).run_job(job.id)
    finished = store.get(job.id)
    assert [c["pages"] for c in gpu.calls] == [4, 1]  # only the 5 unfinished pages
    assert finished.status == jobs.DONE and finished.partial_pages is None


def test_download_so_far_needs_a_paused_job_with_pages(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip"), NAME, JobOptions())
    worker = Worker(store, FakeGpu(), tmp / "work", chunk_size=4)
    with pytest.raises(ValueError, match="Pause"):
        worker.package_partial(job.id)  # queued
    store.cancel(job.id)
    assert store.get(job.id).status == jobs.CANCELLED
    with pytest.raises(ValueError, match="No pages"):
        worker.package_partial(job.id)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("You have exceeded your Pro ZeroGPU quota (60s requested vs. 10s left). Try again in 0:05:00", 330),
        ("You have exceeded your ZeroGPU quota. Try again in 1 day, 2:00:00", 86400 + 7200 + 30),
        ("Space app has reached its GPU limit.", 300),
        ("CUDA out of memory", None),
    ],
)
def test_quota_message_parsing(message, expected):
    assert quota_retry_after(message) == expected


def test_library_lists_stored_archives_and_deletes_orphans(tmp_path):
    from main.jobs import JobOptions, JobStore
    from main.storage import LocalStorage

    storage = LocalStorage(tmp_path / "s")
    store = JobStore(storage)
    name = "[Urakan] Tomo Mama [English].zip"
    storage.write_bytes(f"colorization/colored/20261126-103908-f116bc/{name}", b"zip")
    storage.write_bytes("colorization/raw/20261126-103908-f116bc/x.zip", b"raw")
    storage.write_bytes("colorization/colored/not-a-job/evil.zip", b"zip")  # ignored: not a job id
    items = store.library()
    assert [(i.job_id, i.name, i.size, i.job_status) for i in items] == [("20261126-103908-f116bc", name, 3, None)]
    store.delete_stored("20261126-103908-f116bc")  # no job record: the files go anyway
    assert store.library() == [] and storage.list("colorization/raw/") == []
    import pytest

    with pytest.raises(ValueError):
        store.delete_stored("../raw")
    assert JobOptions()  # options still constructible (import sanity)


def _gray_png(seed: int, size=(300, 420)) -> bytes:
    import numpy as np

    rng = np.random.default_rng(seed)  # screentone-like noise: a PNG that compresses poorly
    buf = io.BytesIO()
    Image.fromarray(rng.integers(150, 255, size[::-1], dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_png_pages_become_jpeg_no_larger_than_the_source(env):
    storage, store, tmp = env
    upload = tmp / "png.zip"
    with zipfile.ZipFile(upload, "w") as zf:
        zf.writestr("00.png", _png((200, 40, 40)))  # colored cover: stays PNG, byte for byte
        for i in range(1, 6):
            zf.writestr(f"{i:02d}.png", _gray_png(i))
        zf.writestr("05.jpg", _jpg(120))  # '05.png' -> '05.jpg' would collide: 05.png stays PNG
        zf.writestr("ComicInfo.xml", "<ComicInfo/>")
    job = store.create(upload, "pngs.cbz", JobOptions())
    run_all(store, FakeGpu(), tmp)
    assert store.get(job.id).status == jobs.DONE
    out = tmp / "out.zip"
    storage.download_file(f"colorization/colored/{job.id}/pngs.cbz", out)
    with zipfile.ZipFile(upload) as a, zipfile.ZipFile(out) as b:
        names = [i.filename for i in b.infolist()]
        assert names == ["00.png", "01.jpg", "02.jpg", "03.jpg", "04.jpg", "05.png", "05.jpg", "ComicInfo.xml"]
        assert b.read("00.png") == a.read("00.png")
        for i in range(1, 5):
            assert Image.open(io.BytesIO(b.read(f"{i:02d}.jpg"))).format == "JPEG"
            assert len(b.read(f"{i:02d}.jpg")) <= len(a.read(f"{i:02d}.png"))
        assert Image.open(io.BytesIO(b.read("05.png"))).format == "PNG"


def test_encode_page_keeps_jpeg_and_webp_formats():
    from main.archive import PageEntry
    from main.jobs import encode_page, output_name

    img = Image.new("RGB", (64, 64), (30, 90, 200))
    assert encode_page(img, PageEntry(1, "a/1.JPG", _jpg(100)))[1] == ".jpg"
    webp = io.BytesIO()
    img.save(webp, "WEBP")
    data, ext = encode_page(img, PageEntry(1, "1.webp", webp.getvalue()))
    assert ext == ".webp" and Image.open(io.BytesIO(data)).format == "WEBP"
    assert output_name("a/1.JPG", ".jpg") == "a/1.JPG" and output_name("a/b.c/1.png", ".jpg") == "a/b.c/1.jpg"


def test_skin_references_from_storage_reach_every_call(env):
    """Pages under references/skin/ go to every GPU call; non-images and unreadable files are skipped."""
    storage, store, tmp = env
    prefix = store.layout.skin_references()
    assert prefix == "colorization/references/skin/"
    storage.write_bytes(prefix + "b.png", _png((230, 180, 160)))
    storage.write_bytes(prefix + "a.jpg", _jpg(200))
    storage.write_bytes(prefix + "broken.png", b"not an image")
    storage.write_bytes(prefix + "notes.txt", b"hello")
    store.create(make_archive(tmp / "upload.zip", n_gray=6), NAME, JobOptions())
    gpu = FakeGpu()
    run_all(store, gpu, tmp)
    assert [c["skin"] for c in gpu.calls] == [2, 2]


def test_no_skin_references_is_fine(env):
    storage, store, tmp = env
    store.create(make_archive(tmp / "upload.zip"), NAME, JobOptions())
    gpu = FakeGpu()
    run_all(store, gpu, tmp)
    assert gpu.calls and all(c["skin"] == 0 for c in gpu.calls)


def _page_colors(worker, job_id):
    pages = sorted((worker.workspace(job_id) / "pages").iterdir())
    return [Image.open(p).convert("RGB").getpixel((5, 5)) for p in pages]


def _mean_dist(colors, rgb):
    return sum(sum(abs(a - b) for a, b in zip(c, rgb, strict=True)) for c in colors) / len(colors)


def test_palette_guard_pulls_stray_blue_on_characters(env):
    """The fake GPU paints every page blue; the cover is red, so blue on a character is pulled in."""
    storage, store, tmp = env
    masks = []
    job = store.create(make_archive(tmp / "upload.zip", n_gray=4), NAME, JobOptions())
    worker = run_all(store, FakeGpu(), tmp, character_mask=lambda im: masks.append(1) or np.ones(im.size[::-1]))
    assert store.get(job.id).status == "done"
    assert len(masks) == 4
    plain = store.create(make_archive(tmp / "upload2.zip", n_gray=4), NAME, JobOptions(palette_guard=False))
    worker = run_all(store, FakeGpu(), tmp, character_mask=lambda im: np.ones(im.size[::-1]))
    guarded, unguarded = _page_colors(worker, job.id), _page_colors(worker, plain.id)
    assert _mean_dist(unguarded, (30, 90, 200)) < _mean_dist(guarded, (30, 90, 200))


def test_palette_guard_failure_keeps_the_page(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=4), NAME, JobOptions())
    run_all(store, FakeGpu(), tmp, character_mask=lambda im: 1 / 0)
    job = store.get(job.id)
    assert job.status == "done" and not job.failed_pages


class FakeHinter:
    """Hints every other page; records the references its skin color came from."""

    def __init__(self, fail=False):
        self.colors, self.pages, self.fail = [], 0, fail

    def skin_color(self, references):
        self.colors.append(len(references))
        return object()

    def hint(self, page, color):
        self.pages += 1
        if self.fail:
            return None  # the real hinter swallows its errors
        return Image.new("RGBA", page.size, (200, 150, 120, 255)) if self.pages % 2 else None


def test_skin_hints_reach_the_gpu(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=4), NAME, JobOptions())
    gpu, hinter = FakeGpu(), FakeHinter()
    run_all(store, gpu, tmp, skin_hinter=hinter)
    assert store.get(job.id).status == "done"
    assert hinter.colors == [1] and hinter.pages == 4  # skin color once per job (from the cover), a hint per page
    hints = [h for call in gpu.calls for h in call["hints"]]
    assert [h is not None for h in hints] == [True, False, True, False]


def test_skin_hints_off_or_empty_send_none(env):
    storage, store, tmp = env
    store.create(make_archive(tmp / "upload.zip", n_gray=4), NAME, JobOptions(skin_hints=False))
    gpu, hinter = FakeGpu(), FakeHinter()
    run_all(store, gpu, tmp, skin_hinter=hinter)
    assert hinter.pages == 0 and all(c["hints"] is None for c in gpu.calls)
    store.create(make_archive(tmp / "upload2.zip", n_gray=4), NAME, JobOptions())
    gpu = FakeGpu()
    run_all(store, gpu, tmp, skin_hinter=FakeHinter(fail=True))
    assert gpu.calls and all(c["hints"] is None for c in gpu.calls)  # no page hinted: no hint list at all


class FakeHairFixer:
    """Turns the first page it gets green; records what it was given."""

    def __init__(self):
        self.calls = []

    def fix(self, pages, gray, colored, references, hair=True, clothes=True):
        self.calls.append(
            {"pages": list(pages), "refs": len(references), "gray_mode": gray(pages[0]).mode, "parts": (hair, clothes)}
        )
        assert colored(pages[0]).mode == "RGB"
        return {pages[0]: Image.new("RGB", colored(pages[0]).size, (20, 200, 40))}


def test_hair_fix_rewrites_the_pages_it_changes(env):
    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=4), NAME, JobOptions())
    fixer = FakeHairFixer()
    run_all(store, FakeGpu(), tmp, hair_fixer=fixer)
    assert store.get(job.id).status == jobs.DONE
    (call,) = fixer.calls
    assert len(call["pages"]) == 4 and call["refs"] == 1 and call["gray_mode"] == "L"  # gray pages; cover as ref
    out = tmp / "out.zip"
    storage.download_file(f"colorization/colored/{job.id}/{NAME}", out)
    with zipfile.ZipFile(out) as b:
        pages = [Image.open(io.BytesIO(b.read(f"Chapter 1/{i}.jpg"))).convert("RGB") for i in range(2, 6)]
    pixels = [p.getpixel((60, 80)) for p in pages]
    assert [p[1] > p[2] for p in pixels] == [True, False, False, False]  # first page green, the rest keep the blue


def test_hair_fix_off_or_without_colored_pages(env):
    storage, store, tmp = env
    store.create(make_archive(tmp / "upload.zip", n_gray=4), NAME, JobOptions(hair_fix=False, clothes_fix=False))
    fixer = FakeHairFixer()
    run_all(store, FakeGpu(), tmp, hair_fixer=fixer)
    assert fixer.calls == []
    store.create(make_archive(tmp / "upload2.zip", n_gray=4), NAME, JobOptions(hair_fix=False))
    run_all(store, FakeGpu(), tmp, hair_fixer=fixer)
    assert [c["parts"] for c in fixer.calls] == [(False, True)]  # clothes alone still runs the pass
    fixer.calls.clear()
    with zipfile.ZipFile(tmp / "gray.zip", "w") as zf:  # no colored page: no cover to compare with
        for i in range(3):
            zf.writestr(f"{i}.jpg", _jpg(100 + i))
    job = store.create(tmp / "gray.zip", NAME, JobOptions())
    run_all(store, FakeGpu(), tmp, hair_fixer=fixer)
    assert store.get(job.id).status == jobs.DONE and fixer.calls == []


def test_animeseg_reuses_exact_labels_across_stages_only_within_job(env):
    from main.colorizer.skin_hints import SkinSegmenter

    class Segmenter(SkinSegmenter):
        def __init__(self):
            self.calls = 0

        def _predict(self, rgb):
            self.calls += 1
            return np.asarray(rgb)[:, :, 0].copy() % 12

    segmenter = Segmenter()
    expected = []

    class Hinter(FakeHinter):
        def hint(self, page, color):
            expected.append(segmenter.labels(page))
            return super().hint(page, color)

    class Fixer:
        def fix(self, pages, gray, colored, references, hair=True, clothes=True):
            for i, labels in zip(pages, expected, strict=True):
                actual = segmenter.labels(gray(i).convert("RGB"))
                np.testing.assert_array_equal(actual, labels, strict=True)
            expected.clear()
            return {}

    _, store, tmp = env
    for n in (1, 2):
        job = store.create(make_archive(tmp / "upload.zip", n_gray=6), NAME, JobOptions())
        gpu = FakeGpu()
        run_all(store, gpu, tmp, skin_hinter=Hinter(), hair_fixer=Fixer())
        assert store.get(job.id).status == jobs.DONE
        assert segmenter.calls == 6 * n
        assert [call["pages"] for call in gpu.calls] == [4, 2]


def test_head_detector_reuses_exact_boxes_across_stages_only_within_job(env):
    from main.colorizer.skin_hints import HEAD_SCORE, BodyPartDetector

    class HeadDetector(BodyPartDetector):
        cache_detections = True

        def __init__(self):
            self.calls = 0

        def _detect(self, rgb, conf):
            self.calls += 1
            tone = int(np.asarray(rgb)[0, 0, 0])
            if tone % 2:
                return []
            return [(10, 10, 50, 50, "head", 0.91), (60, 10, 90, 40, "head", 0.72)]

    heads = HeadDetector()
    expected = []

    class Hinter(FakeHinter):
        def hint(self, page, color):
            expected.append(heads.detect(page, conf=HEAD_SCORE))
            return super().hint(page, color)

    class Fixer:
        def fix(self, pages, gray, colored, references, hair=True, clothes=True):
            for i, boxes in zip(pages, expected, strict=True):
                assert heads.detect(gray(i).convert("RGB"), conf=HEAD_SCORE) == boxes
            expected.clear()
            return {}

    _, store, tmp = env
    for n in (1, 2):
        job = store.create(make_archive(tmp / "upload.zip", n_gray=6), NAME, JobOptions())
        gpu = FakeGpu()
        run_all(store, gpu, tmp, skin_hinter=Hinter(), hair_fixer=Fixer())
        assert store.get(job.id).status == jobs.DONE
        assert heads.calls == 6 * n
        assert [call["pages"] for call in gpu.calls] == [4, 2]

    # Resume starts a fresh cache: chunk 0 pages were finished in run 1 and are recomputed cleanly on resume.
    heads.calls = 0
    expected.clear()
    job3 = store.create(make_archive(tmp / "resume_heads.zip", n_gray=6), "r.zip", JobOptions())
    Worker(
        store, PausingGpu(store, job3.id), tmp / "work", chunk_size=4, skin_hinter=Hinter(), hair_fixer=Fixer()
    ).run_job(job3.id)
    assert store.get(job3.id).status == jobs.CANCELLED
    assert 4 <= heads.calls <= 6  # chunk 0 plus any chunk-1 pages prefetched during GPU 0
    heads.calls = 0
    store.retry(job3.id)

    class ResumeFixer:
        def fix(self, pages, gray, colored, references, hair=True, clothes=True):
            for i in pages:
                heads.detect(gray(i).convert("RGB"), conf=HEAD_SCORE)
            return {}

    run_all(store, FakeGpu(), tmp, skin_hinter=Hinter(), hair_fixer=ResumeFixer())
    assert store.get(job3.id).status == jobs.DONE
    # Run 2: 2 calls in Hinter (chunk 1) + 4 calls in ResumeFixer (chunk 0 recomputed; chunk 1 hit cache) = 6.
    assert heads.calls == 6


def test_cpu_prep_and_postprocess_overlap_with_gpu(env):
    """Chunk N+1's skin hints and chunk N-1's postprocess run while the GPU processes chunk N."""
    import threading

    _, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=8), NAME, JobOptions())
    prep_chunk1_started = threading.Event()
    finish_chunk0_started = threading.Event()
    overlaps = {"prep": False, "finish": False}

    class OverlapHinter(FakeHinter):
        def hint(self, page, color):
            if self.pages == 4:  # first page of chunk 1
                prep_chunk1_started.set()
            return super().hint(page, color)

    class OverlapGpu(FakeGpu):
        def colorize(self, pages, references, chain, options, skin=(), hints=None):
            call_idx = len(self.calls)
            if call_idx == 0:
                overlaps["prep"] = prep_chunk1_started.wait(timeout=2.0)
            elif call_idx == 1:
                overlaps["finish"] = finish_chunk0_started.wait(timeout=2.0)
            return super().colorize(pages, references, chain, options, skin, hints)

    def tracking_mask(im):
        finish_chunk0_started.set()
        return np.ones(im.size[::-1])

    run_all(store, OverlapGpu(), tmp, skin_hinter=OverlapHinter(), character_mask=tracking_mask)
    assert store.get(job.id).status == jobs.DONE
    assert overlaps == {"prep": True, "finish": True}


def test_overlap_keeps_finished_chunk_on_quota_stop_and_stops_prefetched_hints(env):
    """When chunk 1 hits cancel or budget reserve, chunk 0 still saves cleanly and prefetched hints stop early."""
    import threading

    storage, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=12), NAME, JobOptions())
    budget = Budget(storage, limit_seconds=4, per_call_overhead=0)  # chunk 0 fits (3s), chunk 1 does not
    worker = Worker(
        store,
        FakeGpu(),
        tmp / "work",
        chunk_size=4,
        budget=budget,
        call_base_seconds=2,
        call_page_seconds=0,
        skin_hinter=FakeHinter(),
    )
    worker.run_job(job.id)
    waiting = store.get(job.id)
    assert waiting.status == jobs.WAITING_QUOTA and waiting.done_pages == 4
    assert storage.list(f"colorization/jobs/{job.id}/chunks/")  # chunk 0 checkpoint was flushed before pausing

    job2 = store.create(make_archive(tmp / "upload2.zip", n_gray=12), "b.zip", JobOptions())
    hinted_pages = []
    chunk1_hint_started = threading.Event()
    release_chunk1_hint = threading.Event()

    class BlockingChunk1Hinter(FakeHinter):
        def hint(self, page, color):
            idx = len(hinted_pages)
            hinted_pages.append(idx)
            if idx == 4:  # first page of chunk 1, prefetched during GPU 0
                chunk1_hint_started.set()
                release_chunk1_hint.wait(timeout=2.0)
            return super().hint(page, color)

    class CancelDuringGpu0(FakeGpu):
        def colorize(self, pages, references, chain, options, skin=(), hints=None):
            chunk1_hint_started.wait(timeout=2.0)
            store.cancel(job2.id)
            release_chunk1_hint.set()
            return super().colorize(pages, references, chain, options, skin, hints)

    Worker(store, CancelDuringGpu0(), tmp / "work", chunk_size=4, skin_hinter=BlockingChunk1Hinter()).run_job(job2.id)
    paused = store.get(job2.id)
    assert paused.status == jobs.CANCELLED and paused.done_pages == 4
    assert len(hinted_pages) == 5  # page 4 finished, pages 5..7 skipped immediately on cancel


def test_hair_prefetch_overlaps_with_gpu_and_yields_to_chunk_prep(env):
    """Hair prefetch runs during GPU calls, after high-priority chunk prep, and passes results into fix()."""
    import threading

    _, store, tmp = env
    job = store.create(make_archive(tmp / "upload.zip", n_gray=8), NAME, JobOptions())
    events = []
    prefetch_page_started = threading.Event()
    overlapped_gpu = {"ok": False}

    class PrefetchSession:
        def __init__(self, clothes):
            self.clothes = clothes
            self.failed = False
            self.refs = {}
            self.pages = {}

        def prepare_reference(self, index, ref):
            events.append(("ref", index))
            self.refs[index] = True
            return True

        def finalize_references(self):
            events.append(("finalize",))
            return True

        def prepare_page(self, index, page):
            events.append(("page", index))
            self.pages[index] = True
            prefetch_page_started.set()
            return True

    class PrefetchingHairFixer:
        def __init__(self):
            self.received = None

        def start_prefetch(self, clothes=True):
            return PrefetchSession(clothes)

        def fix(self, pages, gray, colored, references, hair=True, clothes=True, prefetch=None):
            self.received = (list(pages), prefetch)
            return {}

    class TrackingHinter(FakeHinter):
        def hint(self, page, color):
            events.append(("hint", self.pages))
            return super().hint(page, color)

    class WaitingGpu(FakeGpu):
        def colorize(self, pages, references, chain, options, skin=(), hints=None):
            if len(self.calls) == 0:
                overlapped_gpu["ok"] = prefetch_page_started.wait(timeout=2.0)
            return super().colorize(pages, references, chain, options, skin, hints)

    fixer = PrefetchingHairFixer()
    run_all(store, WaitingGpu(), tmp, skin_hinter=TrackingHinter(), hair_fixer=fixer)
    assert store.get(job.id).status == jobs.DONE
    assert overlapped_gpu["ok"] is True
    # High-priority chunk 1 hints (4..7) finished before low-priority hair prefetch started.
    assert events.index(("hint", 7)) < events.index(("ref", 0))
    pages_arg, prefetch = fixer.received
    assert prefetch is not None and prefetch.refs == {0: True}
    assert set(prefetch.pages) >= set(pages_arg[:4])


def test_hair_prefetch_skips_pages_without_cover_heads_and_stops_on_cancel(env):
    """When covers have no heads, page prefetch is skipped; cancel stops queued hair prefetch immediately."""
    import threading

    _, store, tmp = env

    # 1. Cover has no heads -> finalize_references() returns False -> 0 page prefetches.
    prepared_pages = []

    class NoCoverSession:
        failed = False

        def prepare_reference(self, index, ref):
            return True

        def finalize_references(self):
            return False

        def prepare_page(self, index, page):
            prepared_pages.append(index)
            return True

    class NoCoverFixer:
        def start_prefetch(self, clothes=True):
            return NoCoverSession()

        def fix(self, pages, gray, colored, references, hair=True, clothes=True, prefetch=None):
            return {}

    job1 = store.create(make_archive(tmp / "no_cover_heads.zip", n_gray=4), NAME, JobOptions())
    run_all(store, FakeGpu(), tmp, hair_fixer=NoCoverFixer())
    assert store.get(job1.id).status == jobs.DONE and prepared_pages == []

    # 2. Cancel during GPU 0 -> remaining idle hair prefetch pages do not run.
    job2 = store.create(make_archive(tmp / "cancel_prefetch.zip", n_gray=8), "c.zip", JobOptions())
    first_page_started = threading.Event()
    release_first_page = threading.Event()
    seen = []

    class BlockingSession:
        failed = False

        def prepare_reference(self, index, ref):
            return True

        def finalize_references(self):
            return True

        def prepare_page(self, index, page):
            seen.append(index)
            if len(seen) == 1:
                first_page_started.set()
                release_first_page.wait(timeout=2.0)
            return True

    class BlockingFixer:
        def start_prefetch(self, clothes=True):
            return BlockingSession()

        def fix(self, pages, gray, colored, references, hair=True, clothes=True, prefetch=None):
            return {}

    class CancelDuringPrefetchGpu(FakeGpu):
        def colorize(self, pages, references, chain, options, skin=(), hints=None):
            if len(self.calls) == 0:
                first_page_started.wait(timeout=2.0)
                store.cancel(job2.id)
                release_first_page.set()
            return super().colorize(pages, references, chain, options, skin, hints)

    Worker(store, CancelDuringPrefetchGpu(), tmp / "work", chunk_size=4, hair_fixer=BlockingFixer()).run_job(job2.id)
    assert store.get(job2.id).status == jobs.CANCELLED
    assert len(seen) == 1  # only the 1 in-flight page finished; the other 7 were skipped


def test_monochrome_tinted_pages_stay_untouched_but_are_excluded_from_references(env):
    from main.references import is_monochrome_tint

    # Indigo duotone line art on white paper (like d7cc1c p2, p182)
    indigo = Image.new("RGB", (120, 160), (255, 255, 255))
    for y in range(20, 140, 6):
        indigo.paste((40, 50, 170), (20, y, 100, y + 2))
    assert is_monochrome_tint(indigo)

    # Full-color page with only peach skin + black ink (like d7cc1c p178): must NOT be filtered
    skin_and_black = Image.new("RGB", (120, 160), (255, 255, 255))
    skin_and_black.paste((245, 195, 170), (20, 20, 100, 120))
    skin_and_black.paste((15, 15, 15), (20, 120, 100, 145))
    assert not is_monochrome_tint(skin_and_black)

    # Solid-color cover: not white-paper line art
    assert not is_monochrome_tint(Image.new("RGB", (120, 160), (200, 40, 40)))

    storage, store, tmp = env
    buf_indigo, buf_full = io.BytesIO(), io.BytesIO()
    indigo.save(buf_indigo, "PNG")
    skin_and_black.save(buf_full, "PNG")
    archive = tmp / "duotone.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("1.png", buf_full.getvalue())  # real color cover
        zf.writestr("2.png", buf_indigo.getvalue())  # indigo duotone inner cover
        zf.writestr("3.jpg", _jpg(150))  # grayscale page

    job = store.create(archive, "duotone.zip", JobOptions())
    gpu = FakeGpu()
    hair_refs = []

    class RecordingFixer:
        def fix(self, pages, gray, colored, references, hair=True, clothes=True, prefetch=None):
            hair_refs.append(len(references))
            return {}

    run_all(store, gpu, tmp, hair_fixer=RecordingFixer())
    done = store.get(job.id)
    assert done.status == jobs.DONE and done.color_pages == 2 and done.to_color == 1
    assert gpu.calls[0]["refs"] == 1  # only the real color cover, not the indigo duotone page
    assert hair_refs == [1]

    out = tmp / "out_duotone.zip"
    storage.download_file(f"colorization/colored/{job.id}/duotone.zip", out)
    with zipfile.ZipFile(out) as zf:
        assert zf.read("2.png") == buf_indigo.getvalue()  # duotone page kept untouched byte-for-byte


def test_filter_reference_pages_drops_duotone_and_banners_but_keeps_lone_night_cover():
    from main.references import filter_reference_pages, is_graphic_banner, natural_skin_fraction

    # Real full-color cover with natural peach skin
    real_cover = Image.new("RGB", (120, 160), (240, 190, 165))
    real_cover.paste((25, 25, 30), (0, 0, 120, 40))

    # Purple-to-hot-pink duotone gradient B&W inner flap (has black ink, zero natural skin)
    duotone = Image.new("RGB", (120, 160), (235, 110, 195))
    duotone.paste((115, 70, 175), (0, 0, 120, 60))
    duotone.paste((10, 10, 10), (20, 20, 40, 140))

    # Neon pink + lime-yellow scanlator credits banner on white paper (like 588ae0 p186)
    banner = Image.new("RGB", (120, 160), (255, 255, 255))
    banner.paste((255, 70, 195), (15, 20, 105, 55))
    banner.paste((210, 255, 10), (15, 70, 105, 105))

    # Night-lit blue cover (lone color page, low white paper, low skin): kept when alone
    night_cover = Image.new("RGB", (120, 160), (65, 85, 130))
    night_cover.paste((120, 130, 165), (20, 20, 100, 140))

    assert natural_skin_fraction(real_cover) > 0.5
    assert natural_skin_fraction(duotone) == 0.0
    assert is_graphic_banner(banner)
    assert not is_graphic_banner(night_cover)
    assert not is_graphic_banner(real_cover)

    # Multi-cover archive: drops duotone & banner, keeps real cover only
    assert filter_reference_pages([(0, real_cover), (1, duotone), (2, banner)]) == [0]
    # Lone neon credits banner in a 0-cover archive: dropped so chunk-0 bootstrap takes over
    assert filter_reference_pages([(0, banner)]) == []
    # Lone night-lit cover: preserved as the archive's only series reference
    assert filter_reference_pages([(0, night_cover)]) == [0]


def test_partial_color_cutout_excluded_from_refs_and_spot_color_bubbles_colorized(env):
    from main.references import filter_reference_pages, is_color_page, is_partial_color, is_spot_color_manga

    # Full-color cover with natural skin
    cover = Image.new("RGB", (120, 160), (240, 190, 165))
    cover.paste((40, 60, 140), (0, 100, 120, 160))

    # Mostly-grayscale manga page with one colored character cutout (like 23725f p2):
    # stays untouched in output (artist-colored cutout) but excluded from series references.
    partial_cutout = Image.new("RGB", (120, 160), (150, 150, 150))
    partial_cutout.paste((240, 190, 165), (90, 20, 118, 120))  # ~15 % peach skin cutout

    # B&W manga page with only neon purple speech bubbles (like 39a28e p59/p60):
    # colorized as a grayscale story page instead of skipped.
    spot_bubbles = Image.new("RGB", (120, 160), (145, 145, 145))
    spot_bubbles.paste((175, 45, 220), (10, 15, 45, 55))  # neon purple bubble (~7 % of page)

    assert not is_partial_color(cover)
    assert is_partial_color(partial_cutout)
    assert not is_spot_color_manga(partial_cutout)
    assert is_color_page(partial_cutout)
    assert filter_reference_pages([(0, cover), (1, partial_cutout)]) == [0]
    assert filter_reference_pages([(0, partial_cutout)]) == []

    assert is_partial_color(spot_bubbles)
    assert is_spot_color_manga(spot_bubbles)
    assert not is_color_page(spot_bubbles)

    storage, store, tmp = env
    buf_cov, buf_part, buf_spot = io.BytesIO(), io.BytesIO(), io.BytesIO()
    cover.save(buf_cov, "PNG")
    partial_cutout.save(buf_part, "PNG")
    spot_bubbles.save(buf_spot, "PNG")
    archive = tmp / "partial.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("1.png", buf_cov.getvalue())
        zf.writestr("2.png", buf_part.getvalue())
        zf.writestr("3.png", buf_spot.getvalue())

    job = store.create(archive, "partial.zip", JobOptions())
    gpu = FakeGpu()
    run_all(store, gpu, tmp)
    done = store.get(job.id)
    assert done.status == jobs.DONE
    assert done.color_pages == 2  # cover + artist-colored cutout
    assert done.to_color == 1  # spot-bubble B&W story page IS colorized
    assert gpu.calls[0]["refs"] == 1  # partial_cutout excluded from Cobra references

    out = tmp / "out_partial.zip"
    storage.download_file(f"colorization/colored/{job.id}/partial.zip", out)
    with zipfile.ZipFile(out) as zf:
        assert zf.read("2.png") == buf_part.getvalue()  # artist cutout kept byte-for-byte
        assert "3.jpg" in zf.namelist()  # spot-bubble page was colorized & encoded


def test_zero_cover_archive_bootstraps_chunk0_references_and_hair_fix(env):
    from main.references import pick_bootstrap_references

    # Clean warm peach page beats a blue-streaked page, a cyan-streaked page, and a near-white page.
    clean = Image.new("RGB", (120, 160), (235, 185, 160))
    blue_bad = Image.new("RGB", (120, 160), (40, 160, 235))
    cyan_bad = Image.new("RGB", (120, 160), (235, 185, 160))
    cyan_bad.paste((155, 215, 220), (0, 0, 120, 20))  # 12.5 % soft cyan (Cb ~ +4, Cr ~ -12)
    blank = Image.new("RGB", (120, 160), (245, 245, 245))
    picked = pick_bootstrap_references([blank, blue_bad, cyan_bad, clean], max_refs=4)
    assert len(picked) == 1

    # On a 0-cover multi-chunk archive, chunk 0 runs with 0 refs, chunk 1 gets the clean chunk-0
    # pages as series refs, and hair_fix runs with clothes=False and black_override=False.
    _, store, tmp = env
    archive = tmp / "nocover.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for i in range(1, 7):
            zf.writestr(f"{i}.jpg", _jpg(150))

    class WarmFakeGpu(FakeGpu):
        def colorize(self, pages, references, chain, options, skin=(), hints=None):
            self.calls.append({"pages": len(pages), "refs": len(references), "chain": len(chain), "skin": len(skin)})
            return GpuResult(images=[Image.new("RGB", p.size, (230, 180, 155)) for p in pages], gpu_seconds=1.0)

    hair_calls = []

    class BootHairFixer:
        def fix(self, pages, gray, colored, references, hair=True, clothes=True, black_override=True):
            hair_calls.append({"refs": len(references), "hair": hair, "clothes": clothes, "black": black_override})
            return {}

    job = store.create(archive, "nocover.zip", JobOptions())
    gpu = WarmFakeGpu()
    run_all(store, gpu, tmp, hair_fixer=BootHairFixer())
    assert store.get(job.id).status == jobs.DONE
    assert [c["refs"] for c in gpu.calls] == [0, 4]
    assert hair_calls == [{"refs": 4, "hair": True, "clothes": False, "black": False}]


def test_zero_cover_chunk0_is_retroactively_palette_guarded(env):
    import numpy as np

    # Single-chunk 0-cover archive (4 pages): 3 clean warm pages + 1 blue/cyan outlier page.
    # Chunk 0 runs with palette=None, then bootstrap builds the warm palette and _guard_chunk0
    # pulls the outlier page's cyan/blue pixels toward the warm palette before packaging.
    storage, store, tmp = env
    archive = tmp / "single_chunk_nocover.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for i in range(1, 5):
            zf.writestr(f"{i}.jpg", _jpg(150))

    class MixedChunk0Gpu(FakeGpu):
        def colorize(self, pages, references, chain, options, skin=(), hints=None):
            outs = []
            for idx, p in enumerate(pages):
                color = (40, 185, 235) if idx == 3 else (230, 180, 155)
                outs.append(Image.new("RGB", p.size, color))
            return GpuResult(images=outs, gpu_seconds=1.0)

    job = store.create(archive, "single_chunk_nocover.zip", JobOptions())
    run_all(
        store,
        MixedChunk0Gpu(),
        tmp,
        character_mask=lambda im: np.ones((im.height, im.width), np.float32),
    )
    assert store.get(job.id).status == jobs.DONE
    out_zip = storage.root / "colorization/colored" / job.id / "single_chunk_nocover.zip"
    with zipfile.ZipFile(out_zip) as zf:
        p4 = np.asarray(Image.open(io.BytesIO(zf.read("4.jpg"))).convert("YCbCr"), np.float32)
    # Page 4 started electric cyan/blue (Cb ~ +40, Cr ~ -55); after retroactive chunk-0 guard it is warm.
    assert float(p4[..., 2].mean() - 128.0) > 0.0
    assert float(p4[..., 1].mean() - 128.0) < 0.0

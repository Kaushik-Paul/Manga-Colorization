"""Tests for the isolated Google Colab GPU fallback (main/colab.py). Pure CPU, no network."""

from __future__ import annotations

import io
import json
import zipfile

import pytest
from PIL import Image

from main import colab, jobs
from main.colorizer.base import ColorizeParams
from main.jobs import Budget, GpuResult, JobOptions, JobStore, Worker
from main.storage import LocalStorage
from tests.test_jobs import NAME, FakeGpu, make_archive


def _result_zip(n_pages: int, color=(40, 180, 90)) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "report.json",
            json.dumps({"backend": "colab", "colab_seconds": 12.3, "peak_vram_gb": 10.3, "gpu_name": "Tesla T4"}),
        )
        for i in range(n_pages):
            ib = io.BytesIO()
            Image.new("RGB", (64, 64), color).save(ib, "JPEG", quality=95)
            zf.writestr(f"{i:03d}.jpg", ib.getvalue())
    return buf.getvalue()


class StubColabGpu:
    """Drop-in stand-in for ColabGpuClient in routing/worker tests."""

    def __init__(self, available: bool = True, fail: Exception | None = None) -> None:
        self._available = available
        self.fail = fail
        self.gpu = "T4"
        self.calls: list[int] = []

    def available(self) -> bool:
        return self._available

    def colorize(self, pages, references, chain, options, skin=(), hints=None) -> GpuResult:
        self.calls.append(len(pages))
        if self.fail:
            raise self.fail
        return GpuResult(
            images=[Image.new("RGB", p.size, (30, 180, 90)) for p in pages],
            gpu_seconds=0.0,
            report={"backend": "colab", "colab_seconds": 12.0},
        )


def test_pack_and_unpack_batch_zip_preserves_counts_and_sparse_hints():
    pages = [Image.new("RGB", (40, 60), (100, 100, 100)) for _ in range(3)]
    refs = [Image.new("RGB", (40, 60), (200, 40, 40))]
    hints = [Image.new("RGBA", (40, 60), (210, 160, 130, 200)), None, Image.new("RGBA", (40, 60), (180, 140, 110, 128))]
    params = ColorizeParams(style="shadow", steps=10, top_k=2, skin_top_k=1)

    raw = colab.pack_batch_zip(pages, refs, [], refs, hints, params, ("scenes",))
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        meta = json.loads(zf.read("meta.json"))
        assert (meta["n_pages"], meta["n_refs"], meta["n_chain"], meta["n_skin"]) == (3, 1, 0, 1)
        assert meta["hint_indices"] == [0, 2]
        assert meta["library_sets"] == ["scenes"]
        assert meta["params"]["steps"] == 10
        assert "hints/000.png" in zf.namelist() and "hints/001.png" not in zf.namelist()

    images, report = colab.unpack_result_zip(_result_zip(3), expected_pages=3)
    assert len(images) == 3 and report["colab_seconds"] == 12.3


def test_wrap_for_fallback_stays_zerogpu_without_valid_token(monkeypatch):
    primary, quota = FakeGpu(), object()

    class S:
        colab_gpu = "T4"
        colab_idle_stop_seconds = 300
        gpu_base_seconds = 10.0

    monkeypatch.delenv("COLAB_OAUTH_TOKEN_JSON", raising=False)
    assert colab.wrap_for_fallback(primary, quota, S()) == (primary, quota)

    monkeypatch.setenv("COLAB_OAUTH_TOKEN_JSON", "{not-json")
    assert colab.wrap_for_fallback(primary, quota, S()) == (primary, quota)

    monkeypatch.setenv("COLAB_OAUTH_TOKEN_JSON", json.dumps({"refresh_token": "x"}))
    gpu_c, bud_c = colab.wrap_for_fallback(primary, quota, S())
    assert isinstance(gpu_c, colab.FallbackGpuClient) and isinstance(bud_c, colab.FallbackBudget)


def test_worker_uses_zerogpu_first_then_colab_at_reserve_without_charging_zerogpu(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.time, "sleep", lambda s: None)
    storage = LocalStorage(tmp_path / "bucket")
    store = JobStore(storage)
    # ZeroGPU budget fits 1 call (3s); 2nd call hits reserve and routes to Colab.
    inner_budget = Budget(storage, limit_seconds=4, per_call_overhead=0)
    primary = FakeGpu()
    stub_colab = StubColabGpu()
    gpu = colab.FallbackGpuClient(primary, inner_budget, stub_colab, call_base_seconds=2, call_page_seconds=0)
    budget = colab.FallbackBudget(inner_budget, stub_colab)

    job = store.create(make_archive(tmp_path / "upload.zip", n_gray=8), NAME, JobOptions())
    worker = Worker(
        store, gpu, tmp_path / "work", chunk_size=4, budget=budget, call_base_seconds=2, call_page_seconds=0
    )
    worker.run_job(job.id)

    done = store.get(job.id)
    assert done.status == jobs.DONE
    assert [c["pages"] for c in primary.calls] == [4]  # chunk 0 on ZeroGPU
    assert stub_colab.calls == [4]  # chunk 1 on Colab
    assert inner_budget.used() == pytest.approx(3.0)  # Colab call did not deduct from ZeroGPU budget


def test_fallback_returns_to_zerogpu_when_quota_resets_and_handles_quota_errors(tmp_path):
    storage = LocalStorage(tmp_path / "bucket")
    quota = Budget(storage, limit_seconds=100, per_call_overhead=0)
    primary = FakeGpu(quota_error="You have exceeded your Pro ZeroGPU quota. Try again in 1:00:00")
    stub_colab = StubColabGpu()
    gpu = colab.FallbackGpuClient(primary, quota, stub_colab)
    pages = [Image.new("RGB", (32, 32), (100, 100, 100))]

    res = gpu.colorize(pages, [], [], JobOptions())
    assert res.gpu_seconds == 0.0 and stub_colab.calls == [1]

    # Once ZeroGPU succeeds again (after reset), primary is used again.
    primary.quota_error = None
    res2 = gpu.colorize(pages, [], [], JobOptions())
    assert res2.gpu_seconds == 3.0 and len(primary.calls) == 2 and stub_colab.calls == [1]


def test_colab_unavailable_pauses_job_cleanly_in_waiting_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.time, "sleep", lambda s: None)
    storage = LocalStorage(tmp_path / "bucket")
    store = JobStore(storage)
    inner_budget = Budget(storage, limit_seconds=0, per_call_overhead=0)  # ZeroGPU already exhausted
    stub_colab = StubColabGpu(fail=colab.ColabUnavailableError("Manual Colab GPU active"))
    gpu = colab.FallbackGpuClient(FakeGpu(), inner_budget, stub_colab, call_base_seconds=2, call_page_seconds=0)
    budget = colab.FallbackBudget(inner_budget, stub_colab)

    job = store.create(make_archive(tmp_path / "upload.zip", n_gray=4), NAME, JobOptions())
    worker = Worker(
        store, gpu, tmp_path / "work", chunk_size=4, budget=budget, call_base_seconds=2, call_page_seconds=0
    )
    worker.run_job(job.id)
    waiting = store.get(job.id)
    assert waiting.status == jobs.WAITING_QUOTA
    assert waiting.wait_until is not None and 250 <= waiting.wait_until - waiting.updated <= 320


class FakeApi:
    def __init__(self, assignments=None, assign_error=None):
        self.assignments = list(assignments or [])
        self.assign_error = assign_error
        self.assigned = 0
        self.unassigned = []

    def list_assignments(self):
        return list(self.assignments)

    def assign(self, accelerator="T4"):
        self.assigned += 1
        if self.assign_error:
            err, self.assign_error = self.assign_error, None
            raise err
        a = colab.ColabAssignment("ep-new", accelerator, 1, "https://colab.test", "tok")
        self.assignments = [a]
        return a

    def unassign(self, endpoint):
        self.unassigned.append(endpoint)
        self.assignments = [a for a in self.assignments if a.endpoint != endpoint]


class FakeJupyter:
    def __init__(self, responses: list[str], out_zip: bytes | None = None):
        self.responses = list(responses)
        self.out_zip = out_zip
        self.uploaded = {}
        self.deleted_files = []
        self.deleted_kernels = []

    def create_kernel(self):
        return "k-1"

    def delete_kernel(self, kid):
        self.deleted_kernels.append(kid)

    def execute(self, kid, code, timeout=600.0):
        return self.responses.pop(0)

    def upload_bytes(self, path, data):
        self.uploaded[path] = data

    def download_bytes(self, path):
        return self.out_zip

    def delete_file(self, path):
        self.deleted_files.append(path)


def test_discover_refuses_manual_browser_vm_and_never_unassigns(monkeypatch):
    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    manual = colab.ColabAssignment("ep-manual", "T4", 1, "https://colab.test", "tok")
    api = FakeApi(assignments=[manual])
    jc = FakeJupyter([json.dumps({"managed": False, "stopping": False})] * 2)
    client = colab.ColabGpuClient(
        token_json='{"refresh_token":"x"}', api=api, jupyter_factory=lambda u, t: jc
    )
    with pytest.raises(colab.ColabUnavailableError, match="manual"):
        client._discover_or_assign()
    assert api.assigned == 0 and api.unassigned == [] and jc.deleted_kernels == ["k-1"]


def test_discover_recovers_from_412_race_by_attaching_to_other_spaces_vm(monkeypatch):
    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    other_vm = colab.ColabAssignment("ep-other", "T4", 1, "https://colab.test", "tok")

    class RaceApi(FakeApi):
        def assign(self, accelerator="T4"):
            self.assignments = [other_vm]  # other Space won the race
            raise colab.TooManyAssignmentsError("412")

    api = RaceApi()
    jc = FakeJupyter([json.dumps({"managed": True, "stopping": False})])
    client = colab.ColabGpuClient(
        token_json='{"refresh_token":"x"}', api=api, jupyter_factory=lambda u, t: jc
    )
    assignment, _, kid = client._discover_or_assign()
    assert assignment.endpoint == "ep-other" and kid == "k-1"


def test_idle_reap_stops_only_when_managed_and_idle(monkeypatch):
    vm = colab.ColabAssignment("ep-1", "T4", 1, "https://colab.test", "tok")

    # Active lease from translator: keep VM running.
    api = FakeApi(assignments=[vm])
    jc_busy = FakeJupyter([json.dumps({"stop": False, "reason": "active_leases", "leases": ["translator"]})])
    client = colab.ColabGpuClient('{"refresh_token":"x"}', api=api, jupyter_factory=lambda u, t: jc_busy)
    client._idle_reap()
    assert api.unassigned == []

    # 0 leases and idle elapsed: unassign managed VM.
    jc_idle = FakeJupyter([json.dumps({"stop": True})])
    client2 = colab.ColabGpuClient('{"refresh_token":"x"}', api=api, jupyter_factory=lambda u, t: jc_idle)
    client2._idle_reap()
    assert api.unassigned == ["ep-1"]


def test_colab_client_colorize_uploads_runs_downloads_and_cleans_up(monkeypatch):
    import sys
    import types

    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    fake_gpu_mod = types.ModuleType("main.gpu")
    fake_gpu_mod.job_params = lambda opts, has_references, has_skin=False: (ColorizeParams(steps=10), ())
    monkeypatch.setitem(sys.modules, "main.gpu", fake_gpu_mod)

    api = FakeApi()
    jc = FakeJupyter(
        responses=[
            json.dumps({"managed": True, "stopping": False}),  # write managed.json
            "READY",  # bootstrap
            json.dumps({"backend": "colab", "colab_seconds": 24.6, "peak_vram_gb": 10.3, "gpu_name": "Tesla T4"}),
        ],
        out_zip=_result_zip(2),
    )
    client = colab.ColabGpuClient(
        '{"refresh_token":"x"}', idle_stop_seconds=300, api=api, jupyter_factory=lambda u, t: jc
    )
    monkeypatch.setattr(client, "_schedule_idle_reap", lambda: None)

    pages = [Image.new("RGB", (64, 64), (120, 120, 120)) for _ in range(2)]
    res = client.colorize(pages, [], [], JobOptions())
    assert len(res.images) == 2 and res.gpu_seconds == 0.0 and res.report["gpu_name"] == "Tesla T4"
    assert api.assigned == 1 and len(jc.uploaded) == 1
    assert len(jc.deleted_files) == 3 and jc.deleted_kernels == ["k-1"]


def test_remote_scripts_compile_as_valid_python():
    scripts = [
        colab._REMOTE_WORKER_SCRIPT,
        colab._build_check_managed_code(True, "kaushikpaul/manga-colorization"),
        colab._build_bootstrap_code("kaushikpaul/manga-colorization"),
        colab._build_run_turn_code("abc123", "/content/colorizer/in.zip", "/content/colorizer/out.zip", "space-1"),
        colab._build_idle_stop_code(300),
    ]
    for src in scripts:
        compile(src, "<remote>", "exec")


# ---- Circuit breaker & retry-hardening tests ----


class _StubResponse:
    def __init__(self, status_code: int, text: str = "{}") -> None:
        self.status_code = status_code
        self.text = text
        self.ok = 200 <= status_code < 300


class _StubSession:
    def __init__(self, responses: list[_StubResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def request(self, method: str, url: str, **kwargs):
        self.calls.append((method, url))
        return self._responses.pop(0)


@pytest.mark.parametrize("status_code", [503, 403])
def test_assign_503_and_403_writes_refused_json_at_bucket_root(tmp_path, status_code):
    storage = LocalStorage(tmp_path / "bucket", prefix="colorization")
    breaker = colab.ColabRefusalBreaker(storage=storage)
    api = colab.ColabApi('{"refresh_token":"x"}', breaker=breaker)
    sess = _StubSession([_StubResponse(status_code, "Service refused")])
    api._session = sess

    with pytest.raises(colab.ColabRefusedError) as exc_info:
        api.assign("T4")
    assert isinstance(exc_info.value, colab.ColabUnavailableError)
    assert exc_info.value.status_code == status_code

    # Written at bucket root (`colab-pool/refused.json`), NOT under `colorization/`.
    root_file = tmp_path / "bucket" / "colab-pool" / "refused.json"
    prefixed_file = tmp_path / "bucket" / "colorization" / "colab-pool" / "refused.json"
    assert root_file.is_file()
    assert not prefixed_file.exists()

    payload = json.loads(root_file.read_text())
    assert payload["source"] == "colorizer"
    assert payload["status_code"] == status_code
    assert payload["timestamp"]
    assert str(status_code) in payload["reason"]


@pytest.mark.parametrize(
    "post_body",
    [
        json.dumps({"outcome": 5}),
        json.dumps({"outcome": "DENYLISTED", "message": "account blocked"}),
        json.dumps({"unexpected": True}),
    ],
)
def test_assign_outcome_5_denylisted_and_unexpected_trip_breaker(tmp_path, post_body):
    storage = LocalStorage(tmp_path / "bucket")
    breaker = colab.ColabRefusalBreaker(storage=storage)
    api = colab.ColabApi('{"refresh_token":"x"}', breaker=breaker)
    sess = _StubSession(
        [
            _StubResponse(200, colab.XSSI_PREFIX + json.dumps({"token": "xsrf-1"})),
            _StubResponse(200, colab.XSSI_PREFIX + post_body),
        ]
    )
    api._session = sess

    with pytest.raises(colab.ColabRefusedError):
        api.assign("T4")
    payload = colab.check_refusal(storage=storage)
    assert payload is not None and payload["source"] == "colorizer"


def test_refusal_disables_colab_restores_zerogpu_budget_and_blocks_further_assigns(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.time, "sleep", lambda s: None)
    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    storage = LocalStorage(tmp_path / "bucket", prefix="colorization")
    breaker = colab.ColabRefusalBreaker(storage=storage)
    api = colab.ColabApi('{"refresh_token":"x"}', breaker=breaker)
    sess = _StubSession(
        [
            _StubResponse(200, colab.XSSI_PREFIX + json.dumps({"assignments": []})),  # list_assignments
            _StubResponse(503, "Quota/abuse refusal"),  # single assign() -> trips breaker
        ]
    )
    api._session = sess

    client = colab.ColabGpuClient('{"refresh_token":"x"}', api=api, breaker=breaker)
    assert client.available() is True

    inner_budget = Budget(storage, limit_seconds=0, per_call_overhead=0)  # ZeroGPU exhausted (waits 86400s)
    budget = colab.FallbackBudget(inner_budget, client)
    assert budget.wait_needed(10) == 0.0  # suppressed while Colab available

    primary = FakeGpu()
    gpu = colab.FallbackGpuClient(primary, inner_budget, client, call_base_seconds=2, call_page_seconds=0)
    store = JobStore(storage)
    job = store.create(make_archive(tmp_path / "upload.zip", n_gray=4), NAME, JobOptions())
    worker = Worker(
        store, gpu, tmp_path / "work", chunk_size=4, budget=budget, call_base_seconds=2, call_page_seconds=0
    )

    import sys
    import types

    fake_gpu_mod = types.ModuleType("main.gpu")
    fake_gpu_mod.job_params = lambda opts, has_references, has_skin=False: (ColorizeParams(steps=10), ())
    monkeypatch.setitem(sys.modules, "main.gpu", fake_gpu_mod)

    worker.run_job(job.id)
    waiting = store.get(job.id)
    assert waiting.status == jobs.WAITING_QUOTA
    # Returned to ZeroGPU's real reset wait (~86400s), NOT the 300s Colab retry loop!
    assert waiting.wait_until is not None and waiting.wait_until - waiting.updated > 3600
    assert "Colab paused after refusal" in waiting.message

    # Breaker is active: available() is False, FallbackBudget stops suppressing ZeroGPU waits.
    assert client.available() is False
    assert budget.wait_needed(10) > 3600

    assign_calls_after_trip = sum(1 for _, url in sess.calls if url.endswith("/assign"))
    assert assign_calls_after_trip == 1

    # Attempting another run or direct assign while locked makes ZERO further Colab HTTP calls.
    with pytest.raises(colab.ColabRefusedError):
        api.assign("T4")
    with pytest.raises(colab.ColabRefusedError):
        client._discover_or_assign()
    assert sum(1 for _, url in sess.calls if url.endswith("/assign")) == 1
    assert len(sess.calls) == 2  # no extra list_assignments() either

    # Subsequent retries in FallbackGpuClient stay on ZeroGPU (never touch Colab).
    primary_ok = FakeGpu()
    gpu_after = colab.FallbackGpuClient(primary_ok, inner_budget, client, call_base_seconds=2, call_page_seconds=0)
    pages = [Image.new("RGB", (32, 32), (100, 100, 100))]
    res = gpu_after.colorize(pages, [], [], JobOptions())
    assert res.gpu_seconds == 3.0 and len(primary_ok.calls) == 1 and len(sess.calls) == 2

    # Clearing the lock re-enables Colab fallback and resumes suppressing ZeroGPU waits.
    assert breaker.clear() is True
    assert colab.check_refusal(storage=storage) is None
    assert client.available() is True
    assert budget.wait_needed(10) == 0.0


def test_assign_rechecks_shared_breaker_written_by_other_space(tmp_path):
    storage = LocalStorage(tmp_path / "bucket")
    breaker = colab.ColabRefusalBreaker(storage=storage, cache_seconds=30.0)
    # Prime negative cache (not refused yet).
    assert breaker.check() is None
    # Another Space (Manga-Translator-OCR) writes colab-pool/refused.json out-of-band.
    colab.write_refusal(503, "Translator hit 503", source="translator", storage=storage)

    api = colab.ColabApi('{"refresh_token":"x"}', breaker=breaker)
    sess = _StubSession([])
    api._session = sess

    # assign() MUST force-recheck GCS and refuse without sending any HTTP request!
    with pytest.raises(colab.ColabRefusedError, match="Translator hit 503"):
        api.assign("T4")
    assert sess.calls == []
    assert breaker.check() is not None


def test_http_412_only_rechecks_list_assignments_and_never_assigns_twice(monkeypatch):
    monkeypatch.setattr(colab.time, "sleep", lambda s: None)

    class Always412EmptyApi(FakeApi):
        def __init__(self):
            super().__init__()
            self.list_calls = 0

        def list_assignments(self):
            self.list_calls += 1
            return list(self.assignments)

        def assign(self, accelerator="T4"):
            self.assigned += 1
            raise colab.TooManyAssignmentsError("HTTP 412")

    api = Always412EmptyApi()
    client = colab.ColabGpuClient('{"refresh_token":"x"}', api=api)
    with pytest.raises(colab.ColabUnavailableError, match="412"):
        client._discover_or_assign()

    # Exactly 1 assign() attempt, 2 list_assignments() calls (initial discovery + single 412 re-check).
    assert api.assigned == 1
    assert api.list_calls == 2


def test_local_work_dir_refusal_helpers_round_trip(tmp_path):
    work_dir = tmp_path / "work"
    assert colab.check_refusal(work_dir=work_dir) is None
    payload = colab.write_refusal(403, "Forbidden", work_dir=work_dir)
    assert payload["source"] == "colorizer" and payload["status_code"] == 403
    assert (work_dir / "colab-pool" / "refused.json").is_file()
    loaded = colab.check_refusal(work_dir=work_dir)
    assert loaded == payload
    assert colab.clear_refusal(work_dir=work_dir) is True
    assert colab.check_refusal(work_dir=work_dir) is None
    assert colab.clear_refusal(work_dir=work_dir) is False


def test_refusal_cache_avoids_spamming_storage(tmp_path):
    storage = LocalStorage(tmp_path / "bucket")
    reads = 0
    orig_read = storage.read_bytes

    def counting_read(key):
        nonlocal reads
        reads += 1
        return orig_read(key)

    storage.read_bytes = counting_read
    breaker = colab.ColabRefusalBreaker(storage=storage, cache_seconds=30.0)
    assert breaker.check() is None
    assert breaker.check() is None
    assert breaker.check() is None
    assert reads == 1
    assert breaker.check(force=True) is None
    assert reads == 2


def test_run_turn_script_enforces_req_id_busy_guard_and_hash_check():
    turn = colab._build_run_turn_code(
        "req99", "/content/colorizer/in_req99.zip", "/content/colorizer/out_req99.zip", "sp"
    )
    assert 'resp_req99.json' in turn
    assert 'not busy_file.exists()' in turn
    assert 'not req_file.exists()' in turn
    assert 'expected_hash' in turn
    assert "Path('/content/colorizer/out_req99.zip').is_file()" in turn
    assert 'resp_{req_id}.json' in colab._REMOTE_WORKER_SCRIPT
    assert 'WORKER_HASH' in colab._REMOTE_WORKER_SCRIPT
    assert 'BUSY.unlink(missing_ok=True)' in colab._REMOTE_WORKER_SCRIPT
    # Keepalive dots before JSON still parse cleanly via _parse_last_json.
    parsed = colab._parse_last_json('......\n{"backend": "colab", "colab_seconds": 18.2}\n')
    assert parsed["backend"] == "colab"


def test_colab_client_retries_once_on_transport_error_then_succeeds(monkeypatch):
    import sys
    import types

    import requests

    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    fake_gpu_mod = types.ModuleType("main.gpu")
    fake_gpu_mod.job_params = lambda opts, has_references, has_skin=False: (ColorizeParams(steps=10), ())
    monkeypatch.setitem(sys.modules, "main.gpu", fake_gpu_mod)

    class FlakyDownloadJupyter(FakeJupyter):
        def __init__(self, fail_download: bool) -> None:
            super().__init__(
                responses=[
                    json.dumps({"managed": True, "stopping": False}),
                    "READY",
                    "...\n"
                    + json.dumps(
                        {"backend": "colab", "colab_seconds": 15.0, "peak_vram_gb": 10.1, "gpu_name": "T4"}
                    ),
                ],
                out_zip=_result_zip(2),
            )
            self._fail_download = fail_download

        def download_bytes(self, path):
            if self._fail_download:
                raise requests.HTTPError("404 Client Error: Not Found")
            return super().download_bytes(path)

    attempts = [FlakyDownloadJupyter(fail_download=True), FlakyDownloadJupyter(fail_download=False)]
    api = FakeApi()
    client = colab.ColabGpuClient(
        '{"refresh_token":"x"}',
        idle_stop_seconds=300,
        api=api,
        jupyter_factory=lambda u, t: attempts.pop(0),
    )
    monkeypatch.setattr(client, "_schedule_idle_reap", lambda: None)

    pages = [Image.new("RGB", (64, 64), (120, 120, 120)) for _ in range(2)]
    res = client.colorize(pages, [], [], JobOptions())
    assert len(res.images) == 2 and attempts == []


def test_colab_persistent_transport_error_pauses_in_waiting_quota_not_uncolored_done(tmp_path, monkeypatch):
    import sys
    import types

    import requests

    monkeypatch.setattr(jobs.time, "sleep", lambda s: None)
    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    fake_gpu_mod = types.ModuleType("main.gpu")
    fake_gpu_mod.job_params = lambda opts, has_references, has_skin=False: (ColorizeParams(steps=10), ())
    monkeypatch.setitem(sys.modules, "main.gpu", fake_gpu_mod)

    class Always404Jupyter(FakeJupyter):
        def __init__(self) -> None:
            super().__init__(
                responses=[
                    json.dumps({"managed": True, "stopping": False}),
                    "READY",
                    json.dumps({"backend": "colab", "colab_seconds": 15.0}),
                ],
                out_zip=None,
            )

        def download_bytes(self, path):
            raise requests.HTTPError("404 Client Error: Not Found")

    storage = LocalStorage(tmp_path / "bucket")
    store = JobStore(storage)
    inner_budget = Budget(storage, limit_seconds=0, per_call_overhead=0)
    api = FakeApi()
    colab_client = colab.ColabGpuClient(
        '{"refresh_token":"x"}',
        idle_stop_seconds=300,
        api=api,
        jupyter_factory=lambda u, t: Always404Jupyter(),
    )
    monkeypatch.setattr(colab_client, "_schedule_idle_reap", lambda: None)
    gpu = colab.FallbackGpuClient(FakeGpu(), inner_budget, colab_client, call_base_seconds=2, call_page_seconds=0)
    budget = colab.FallbackBudget(inner_budget, colab_client)

    job = store.create(make_archive(tmp_path / "upload.zip", n_gray=4), NAME, JobOptions())
    worker = Worker(
        store, gpu, tmp_path / "work", chunk_size=4, budget=budget, call_base_seconds=2, call_page_seconds=0
    )
    worker.run_job(job.id)
    paused = store.get(job.id)
    assert paused.status == jobs.WAITING_QUOTA
    assert paused.failed_pages == []
    assert paused.done_pages == 0

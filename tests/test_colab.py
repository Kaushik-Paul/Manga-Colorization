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

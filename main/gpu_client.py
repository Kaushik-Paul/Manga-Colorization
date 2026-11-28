"""How background jobs reach the GPU.

`SpaceGpuClient` (on the Space): parks the pages in `main.gpu.HANDOFF`, then calls this Space's
own `/gpu_handoff` endpoint through the Hugging Face proxy with the owner's HF_TOKEN, so the
GPU call runs inside an authenticated request and ZeroGPU bills the owner's PRO quota (a call
without a request would fall back to the tiny anonymous quota). Only a random id and the
internal key cross HTTP.

`DirectGpuClient` (local development): calls the GPU function in-process.
"""

from __future__ import annotations

import logging
import threading

from main import auth
from main.jobs import GpuResult, JobOptions

log = logging.getLogger(__name__)


def _result(request) -> GpuResult:
    results, gpu_info, cached = request.result
    return GpuResult(
        images=[r[0] for r in results],
        gpu_seconds=float(gpu_info["gpu_function_seconds"]),
        report={"gpu": gpu_info, "library_index_cached": cached, "pages": [r[3] for r in results]},
    )


class SpaceGpuClient:
    def __init__(self, space_id: str, hf_token: str) -> None:
        self.space_id = space_id
        self.hf_token = hf_token
        self._client = None
        self._lock = threading.Lock()

    def _get_client(self):
        with self._lock:
            if self._client is None:
                from gradio_client import Client

                self._client = Client(self.space_id, hf_token=self.hf_token, verbose=False)
            return self._client

    def colorize(self, pages, references, chain, options: JobOptions, skin=(), hints=None) -> GpuResult:
        from main.gpu import HANDOFF, HandoffRequest, job_params

        params, library_sets = job_params(options, has_references=bool(references), has_skin=bool(skin))
        request = HandoffRequest(list(pages), list(references), list(chain), params, library_sets, list(skin), hints)
        handoff_id = HANDOFF.put(request)
        try:
            self._get_client().predict(handoff_id, auth.internal_key(), api_name="/gpu_handoff")
        except Exception as exc:
            if request.error is not None:  # the real error (e.g. ZeroGPU quota), not the HTTP wrapper
                raise RuntimeError(str(request.error)) from exc
            with self._lock:
                self._client = None  # reconnect next time (Space restarted, network blip, ...)
            raise RuntimeError(f"GPU endpoint call failed: {exc}") from exc
        finally:
            HANDOFF.pop(handoff_id)
        if request.result is None:
            raise RuntimeError("GPU endpoint returned without a result")
        return _result(request)

    def anchor_ping(self) -> dict:
        """Tiny GPU call through the Space's own `/gpu_anchor` endpoint (owner's quota)."""
        try:
            return self._get_client().predict(auth.internal_key(), api_name="/gpu_anchor")
        except Exception:
            with self._lock:
                self._client = None
            raise


class DirectGpuClient:
    """In-process call (local development only; on ZeroGPU it would use the anonymous quota)."""

    def colorize(self, pages, references, chain, options: JobOptions, skin=(), hints=None) -> GpuResult:
        from main.gpu import HandoffRequest, job_params, run_batch

        params, library_sets = job_params(options, has_references=bool(references), has_skin=bool(skin))
        request = HandoffRequest(list(pages), list(references), list(chain), params, library_sets, list(skin), hints)
        request.result = run_batch(
            request.pages, request.references, params, library_sets, request.chain, request.skin, hints
        )
        return _result(request)

"""The real ZeroGPU quota of the token's owner: the numbers on huggingface.co/settings/billing.

Source: the Hub's billing usage stream, `GET /api/settings/billing/usage/live` (server-sent
events). Its `usage` event carries

    "zeroGpu": {"base": 2400, "current": 1109.3, "resetsAt": "2026-11-27T06:52:43Z", ...}

with `base` the daily quota and `current` the seconds LEFT (it goes down as GPU time is
used; checked against the billing page on 2026-11-26). The quota resets once a day at
`resetsAt`; it is not a rolling window.

This is the endpoint the billing page itself uses, not a documented API, so every caller
copes with `None` (the UI hides the quota, the worker falls back to our own rolling
`main.jobs.Budget`). ZeroGPU's own quota errors stay the final guard either way.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

log = logging.getLogger(__name__)

USAGE_URL = "https://huggingface.co/api/settings/billing/usage/live"


class QuotaError(RuntimeError):
    pass


@dataclass(frozen=True)
class QuotaSnapshot:
    limit_s: float  # daily ZeroGPU quota (PRO: 2400 s)
    left_s: float  # seconds left until the reset
    resets_at: float  # unix time of the next reset
    fetched_at: float  # unix time the Hub reported these numbers

    @property
    def used_s(self) -> float:
        return max(0.0, self.limit_s - self.left_s)


def parse_usage(payload: dict, now: float | None = None) -> QuotaSnapshot | None:
    """`zeroGpu` block of a usage event, or None if it isn't there / isn't understood."""
    zg = payload.get("zeroGpu")
    if not isinstance(zg, dict):
        return None
    now = time.time() if now is None else now
    try:
        limit, left = float(zg["base"]), float(zg["current"])
        if zg.get("resetsAt") is None and left >= limit:
            # Nothing used since the last reset: the Hub sends `resetsAt: null` (seen 2026-11-28).
            # The clock starts with the first use, so a full day is the latest the next reset can be.
            resets = now + 86400
        else:
            resets = datetime.fromisoformat(str(zg["resetsAt"]).replace("Z", "+00:00")).timestamp()
    except (KeyError, TypeError, ValueError):
        return None
    if limit <= 0:
        return None
    return QuotaSnapshot(limit, max(0.0, min(left, limit)), resets, now)


def fetch_quota(token: str, timeout: float = 10.0) -> QuotaSnapshot:
    """One request: read the stream until the first usage event, then hang up."""
    import httpx

    headers = {"Authorization": f"Bearer {token}", "Accept": "text/event-stream"}
    with httpx.stream("GET", USAGE_URL, headers=headers, timeout=timeout) as response:
        if response.status_code != 200:
            raise QuotaError(f"Hub billing usage returned HTTP {response.status_code}")
        started = time.monotonic()
        for line in response.iter_lines():
            if line.startswith("data:"):
                try:
                    snapshot = parse_usage(json.loads(line[5:]))
                except ValueError:
                    snapshot = None
                if snapshot:
                    return snapshot
            if time.monotonic() - started > timeout:
                break
    raise QuotaError("Hub billing usage had no ZeroGPU numbers")


class HubQuota:
    """Quota guard for the worker (same interface as `main.jobs.Budget`) and the UI's numbers.

    - Fetches at most every `max_age` seconds; in between, subtracts what the worker
      recorded since the last fetch, so a long job doesn't run on stale numbers.
    - Keeps `reserve_seconds` untouched: the worker stops before the quota is gone, because
      past zero ZeroGPU can bill prepaid credits and this project spends nothing.
    - On fetch errors: keeps the last numbers for up to an hour, else delegates to
      `fallback` (our own rolling budget). Retries no more than every `retry_seconds`.
    """

    STALE_AFTER = 3600.0
    CALL_OVERHEAD = 3.0  # charged time beyond the GPU function's own (startup, transfer)

    def __init__(
        self,
        token: str | None,
        reserve_seconds: float,
        fallback=None,
        fetch: Callable[[str], QuotaSnapshot] = fetch_quota,
        max_age: float = 60.0,
        retry_seconds: float = 120.0,
    ) -> None:
        self.token = token
        self.reserve = reserve_seconds
        self.fallback = fallback
        self._fetch = fetch
        self.max_age = max_age
        self.retry_seconds = retry_seconds
        self._lock = threading.Lock()
        self._fetching = threading.Lock()
        self._snap: QuotaSnapshot | None = None
        self._spent = 0.0  # recorded since the last fetch
        self._failed_at = 0.0

    # ---- numbers ----

    def snapshot(self, max_age: float | None = None) -> QuotaSnapshot | None:
        """Current quota (fetched if older than `max_age`), or None if unknown."""
        if not self.token:
            return None
        now = time.time()
        max_age = self.max_age if max_age is None else max_age
        with self._lock:
            snap, failed_at = self._snap, self._failed_at
        fresh = snap is not None and now - snap.fetched_at < max_age and now < snap.resets_at
        if not fresh and now - failed_at >= min(self.retry_seconds, max_age + 1):
            if self._fetching.acquire(blocking=False):  # one fetch at a time; others use what we have
                try:
                    snap = self._fetch(self.token)
                    with self._lock:
                        self._snap, self._spent, self._failed_at = snap, 0.0, 0.0
                except Exception as exc:
                    log.warning("Could not read the ZeroGPU quota from the Hub: %s", exc)
                    with self._lock:
                        self._failed_at = now
                finally:
                    self._fetching.release()
        return self._current(now)

    def refresh(self) -> QuotaSnapshot | None:
        return self.snapshot(max_age=0)

    def _current(self, now: float) -> QuotaSnapshot | None:
        with self._lock:
            snap, spent = self._snap, self._spent
        if snap is None or now - snap.fetched_at > self.STALE_AFTER:
            return None
        if now >= snap.resets_at:  # the daily reset passed since we fetched
            return QuotaSnapshot(snap.limit_s, snap.limit_s, snap.resets_at + 86400, snap.fetched_at)
        return QuotaSnapshot(snap.limit_s, max(0.0, snap.left_s - spent), snap.resets_at, snap.fetched_at)

    # ---- Budget interface (used by main.jobs.Worker) ----

    @property
    def limit(self) -> float:
        snap = self._current(time.time())
        return snap.limit_s if snap else (self.fallback.limit if self.fallback else 0.0)

    def used(self, now: float | None = None) -> float:
        snap = self._current(time.time())
        if snap:
            return snap.used_s
        return self.fallback.used(now) if self.fallback else 0.0

    def wait_needed(self, next_call: float, now: float | None = None) -> float:
        """Seconds until a call of `next_call` GPU seconds fits (0 = go ahead)."""
        snap = self.snapshot()
        if snap is None:
            return self.fallback.wait_needed(next_call, now) if self.fallback else 0.0
        if snap.left_s - self.reserve >= next_call:
            return 0.0
        return max(60.0, snap.resets_at - time.time() + 60.0)

    def record(self, gpu_seconds: float, now: float | None = None) -> None:
        with self._lock:
            self._spent += gpu_seconds + self.CALL_OVERHEAD
        if self.fallback:
            self.fallback.record(gpu_seconds, now)

    def save(self) -> None:
        if self.fallback:
            self.fallback.save()

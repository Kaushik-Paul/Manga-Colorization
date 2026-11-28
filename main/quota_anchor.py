"""Keeps the daily ZeroGPU reset at a fixed time of day (default 00:30 Asia/Kolkata).

How the quota resets (observed on the Hub's billing stream, not documented): after a reset the
quota sits full with `resetsAt: null`; the first GPU use after that starts a 24 h clock, and the
next reset is 24 h after that first use. Left alone, the reset time follows whenever the first
job of the day happens to start, so it wanders and a day's quota can sit unused for hours.

`QuotaAnchor` makes the first use of each day a tiny GPU call (`ping`, a few seconds of quota)
at the anchor time, so the next reset lands there again.

- It only ever pings a quota that is completely unused since its reset, so it can never take
  the quota toward the reserve or into prepaid credits.
- Moving the reset to the anchor the first time needs the GPU to stay unused from a reset until
  the next anchor time (once). While that doesn't happen, the anchor simply tries every night.
- Drift: the reset can only be moved later, never earlier (nothing can start the clock before
  the quota refills). Each ping therefore lands a little after the refill and the reset creeps
  later by that delay every day. To keep the delay to seconds, the anchor wakes exactly at
  `resetsAt` and polls every few seconds until the Hub shows the refill. If the reset still ends
  up more than `tolerance` after the anchor time (months to years at that pace, or a job that ran
  across the refill), it is not pinged; the quota then refills unused and the next anchor time
  pings it, moving the reset back to the anchor exactly.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from main.quota import QuotaSnapshot

log = logging.getLogger(__name__)

DAY = 86400.0


def parse_anchor(value: str) -> tuple[int, int] | None:
    """'00:30' -> (0, 30); '' / 'off' -> None (disabled)."""
    value = value.strip().lower()
    if value in ("", "off", "none", "disabled"):
        return None
    hours, minutes = (int(part) for part in value.split(":"))
    if not (0 <= hours < 24 and 0 <= minutes < 60):
        raise ValueError(f"Bad anchor time {value!r} (want HH:MM)")
    return hours, minutes


def is_unused(snap: QuotaSnapshot) -> bool:
    """Nothing used since the last reset: the Hub sends the full quota (and `resetsAt: null`).
    A `resetsAt` that has passed isn't enough: our clock may run ahead of the Hub's, and a ping
    that still lands in the old window would leave the new one to start whenever a job comes."""
    return snap.left_s >= snap.limit_s - 0.5


class QuotaAnchor:
    POLL_SECONDS = 1800.0  # idle check, also notices quota used by other Spaces
    REFILL_POLL_SECONDS = 5.0  # right after `resetsAt`, until the Hub shows the refill
    REFILL_POLL_FOR = 180.0
    LATE_POLL_SECONDS = 60.0  # after that, while still inside the window
    RETRY_SECONDS = 120.0  # after a failed ping or Hub read
    MAX_ATTEMPTS = 3  # pings per anchor occurrence

    def __init__(
        self,
        fetch: Callable[[], QuotaSnapshot],
        ping: Callable[[], None],
        anchor: tuple[int, int] = (0, 30),
        tz: str = "Asia/Kolkata",
        tolerance_seconds: float = 3600.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._fetch = fetch
        self._ping = ping
        self.anchor = anchor
        self.tz = ZoneInfo(tz)
        self.tolerance = tolerance_seconds
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._attempts: dict[float, int] = {}  # anchor occurrence -> pings tried
        self._done: set[float] = set()  # anchor occurrences already pinged
        self.last: dict = {}  # last ping, for logs and checks

    # ---- time of day ----

    def last_anchor(self, now: float) -> float:
        """Unix time of the most recent anchor time at or before `now` (in `tz`)."""
        local = datetime.fromtimestamp(now, self.tz)
        at = local.replace(hour=self.anchor[0], minute=self.anchor[1], second=0, microsecond=0)
        if at > local:
            at -= timedelta(days=1)
        return at.timestamp()

    def next_anchor(self, now: float) -> float:
        local = datetime.fromtimestamp(self.last_anchor(now), self.tz)
        return (local + timedelta(days=1)).timestamp()

    # ---- decision (pure, tested) ----

    def plan(self, snap: QuotaSnapshot, now: float) -> tuple[bool, float]:
        """(ping now?, seconds until the next check)."""
        occurrence = self.last_anchor(now)
        in_window = now - occurrence <= self.tolerance
        next_check = self.next_anchor(now) - now
        if is_unused(snap):
            if in_window and occurrence not in self._done and self._attempts.get(occurrence, 0) < self.MAX_ATTEMPTS:
                return True, 0.0
        elif snap.resets_at > now:
            next_check = min(next_check, snap.resets_at - now + 1.0)  # wake right at the refill
        elif now - snap.resets_at < self.REFILL_POLL_FOR:
            next_check = self.REFILL_POLL_SECONDS  # reset time passed, Hub not caught up yet
        elif in_window:
            next_check = self.LATE_POLL_SECONDS
        return False, max(1.0, min(next_check, self.POLL_SECONDS))

    # ---- loop ----

    def step(self) -> float:
        """One check (and maybe a ping). Returns seconds to sleep."""
        now = self._clock()
        try:
            snap = self._fetch()
        except Exception as exc:
            log.warning("Quota anchor: could not read the quota: %s", exc)
            return self.RETRY_SECONDS
        ping, wait = self.plan(snap, now)
        if not ping:
            return wait
        occurrence = self.last_anchor(now)
        self._attempts[occurrence] = self._attempts.get(occurrence, 0) + 1
        started = self._clock()
        try:
            self._ping()
        except Exception as exc:
            log.warning("Quota anchor: GPU ping failed: %s", exc)
            return self.RETRY_SECONDS
        self._done.add(occurrence)
        self._attempts = {k: v for k, v in self._attempts.items() if k >= occurrence}
        self._done = {k for k in self._done if k >= occurrence}
        self.last = {"pinged_at": started, "late_by_s": round(started - occurrence, 1)}
        try:
            after = self._fetch()
            self.last.update(resets_at=after.resets_at, used_s=round(after.used_s, 1))
            log.info(
                "Quota anchor: pinged %.0f s after the anchor time, used %.1f s; next reset %s",
                started - occurrence,
                after.used_s,
                datetime.fromtimestamp(after.resets_at, self.tz).isoformat(timespec="seconds"),
            )
        except Exception as exc:
            log.info("Quota anchor: pinged %.0f s after the anchor time (%s)", started - occurrence, exc)
        return self.RETRY_SECONDS

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="quota-anchor", daemon=True)
            self._thread.start()
            log.info("Quota anchor: daily reset kept at %02d:%02d %s", self.anchor[0], self.anchor[1], self.tz.key)

    def stop(self) -> None:
        self._stop.set()

    STARTUP_DELAY = 60.0  # the ping goes through this Space's own HTTP endpoint: let it come up first

    def _run(self) -> None:
        self._stop.wait(self.STARTUP_DELAY)
        while not self._stop.is_set():
            try:
                wait = self.step()
            except Exception:  # never let the thread die
                log.exception("Quota anchor: unexpected error")
                wait = self.RETRY_SECONDS
            self._stop.wait(wait)

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from main.quota import QuotaSnapshot
from main.quota_anchor import QuotaAnchor, parse_anchor

IST = ZoneInfo("Asia/Kolkata")


def at(text: str) -> float:
    """'2026-11-30 00:30:00' in IST -> unix time."""
    return datetime.fromisoformat(text).replace(tzinfo=IST).timestamp()


def unused(now: float) -> QuotaSnapshot:  # what parse_usage makes of `resetsAt: null`
    return QuotaSnapshot(2400, 2400, now + 86400, now)


def used(left: float, resets_at: float, now: float) -> QuotaSnapshot:
    return QuotaSnapshot(2400, left, resets_at, now)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def make(now, snaps, ping_errors=()):
    """Anchor at 00:30 IST with a fake clock, a list of quota readings and a ping recorder."""
    clock, pings, errors = Clock(now), [], list(ping_errors)

    def fetch():
        snap = snaps.pop(0)
        if isinstance(snap, Exception):
            raise snap
        return snap

    def ping():
        pings.append(clock.now)
        if errors:
            raise errors.pop(0)

    qa = QuotaAnchor(fetch, ping, anchor=(0, 30), tz="Asia/Kolkata", tolerance_seconds=3600, clock=clock)
    return qa, clock, pings


def test_parse_anchor():
    assert parse_anchor("00:30") == (0, 30) and parse_anchor(" 23:05 ") == (23, 5)
    assert parse_anchor("") is None and parse_anchor("off") is None
    with pytest.raises(ValueError):
        parse_anchor("24:00")


def test_anchor_times_follow_the_time_zone():
    qa, _, _ = make(0, [])
    assert qa.last_anchor(at("2026-11-30 00:30:00")) == at("2026-11-30 00:30:00")
    assert qa.last_anchor(at("2026-11-30 00:29:59")) == at("2026-11-29 00:30:00")
    assert qa.next_anchor(at("2026-11-30 13:00:00")) == at("2026-12-01 00:30:00")


def test_pings_an_unused_quota_at_the_anchor_time():
    """Switch-over night: the quota refilled at 13:33 and stayed unused, so 00:30 starts the clock."""
    now = at("2026-11-30 00:30:00")
    qa, clock, pings = make(now, [unused(now), used(2397, now + 86400, now)])
    qa.step()
    assert pings == [now]
    assert qa.last["late_by_s"] == 0 and qa.last["resets_at"] == now + 86400


def test_unused_outside_the_window_waits_for_the_next_anchor():
    """Daytime refill (13:33): no ping, so the quota stays unused until 00:30 moves the reset there."""
    now = at("2026-11-29 13:33:50")
    qa, _, pings = make(now, [])
    ping, wait = qa.plan(unused(now), now)
    assert not ping and wait == qa.POLL_SECONDS  # re-checks every 30 min until 00:30
    late = at("2026-11-30 00:10:00")
    assert qa.plan(unused(late), late) == (False, 20 * 60)  # wakes exactly at 00:30


def test_wakes_right_at_the_refill_to_keep_drift_to_seconds():
    """Anchored: the reset is 00:30:04; the check lands 1 s after it, not up to 30 min later."""
    now, reset = at("2026-11-30 00:10:00"), at("2026-11-30 00:30:04")
    qa, _, _ = make(now, [])
    assert qa.plan(used(100, reset, now), now) == (False, 20 * 60)  # 00:30 comes first
    now = at("2026-11-30 00:30:00")
    assert qa.plan(used(100, reset, now), now) == (False, 5.0)  # then 1 s after the reset
    # The reset time passed but the Hub still shows the old numbers: poll every 5 s.
    late = reset + 2
    assert qa.plan(used(100, reset, late), late) == (False, qa.REFILL_POLL_SECONDS)
    # Refill shown: ping, 5 s after the anchor time.
    assert qa.plan(unused(reset + 1), reset + 1) == (True, 0.0)


def test_drift_past_the_tolerance_resets_to_the_anchor():
    """A refill more than an hour after 00:30 isn't pinged: it stays unused and the next 00:30
    pings it, which puts the reset back at 00:30 exactly."""
    refill = at("2026-11-30 01:31:00")
    qa, _, _ = make(refill, [])
    ping, wait = qa.plan(unused(refill), refill)
    assert not ping
    next_night = at("2026-12-01 00:30:00")
    assert qa.plan(unused(next_night), next_night) == (True, 0.0)


def test_never_pings_a_used_quota():
    """Anything used since the reset (a job, another Space): the anchor stays out of it."""
    now = at("2026-11-30 00:31:00")
    qa, _, _ = make(now, [])
    assert qa.plan(used(2399, now + 86000, now), now)[0] is False


def test_one_ping_per_night_even_if_the_hub_still_shows_unused():
    """A ping that didn't reach the owner's quota must not turn into a ping loop."""
    now = at("2026-11-30 00:30:00")
    qa, clock, pings = make(now, [unused(now), unused(now), unused(now + 120)])
    qa.step()
    clock.now = now + 120
    qa.step()
    assert pings == [now]
    tomorrow = at("2026-12-01 00:30:00")
    assert qa.plan(unused(tomorrow), tomorrow)[0] is True


def test_failed_pings_retry_a_few_times():
    now = at("2026-11-30 00:30:00")
    errors = [RuntimeError("Space restarting")] * 3
    snaps = [unused(now)] * 5
    qa, clock, pings = make(now, snaps, ping_errors=errors)
    for i in range(3):
        clock.now = now + i * 120
        assert qa.step() == qa.RETRY_SECONDS
    clock.now = now + 360
    assert qa.step() == qa.POLL_SECONDS  # the 4th check gives up for tonight
    assert len(pings) == qa.MAX_ATTEMPTS


def test_hub_errors_back_off():
    now = at("2026-11-30 00:30:00")
    qa, _, pings = make(now, [RuntimeError("HTTP 500")])
    assert qa.step() == qa.RETRY_SECONDS and pings == []

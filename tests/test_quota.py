from main.quota import HubQuota, QuotaSnapshot, parse_usage

EVENT = {"zeroGpu": {"base": 2400, "current": 1109.26, "resetsAt": "2026-11-27T06:52:43.403Z", "overquotaUsed": 0}}


class FakeFallback:
    limit = 2160

    def __init__(self):
        self.recorded = []

    def wait_needed(self, next_call, now=None):
        return 42.0

    def used(self, now=None):
        return 7.0

    def record(self, gpu_seconds, now=None):
        self.recorded.append(gpu_seconds)

    def save(self):
        pass


def test_parse_usage():
    snap = parse_usage(EVENT, now=1.0)
    assert snap.limit_s == 2400 and round(snap.left_s, 2) == 1109.26 and round(snap.used_s) == 1291
    assert snap.resets_at == 1795762363.403
    assert parse_usage({}) is None and parse_usage({"zeroGpu": {"base": 2400}}) is None


def test_parse_usage_untouched_day():
    """Nothing used since the reset: `resetsAt` is null and the whole quota is left."""
    snap = parse_usage({"zeroGpu": {"base": 2400, "current": 2400, "resetsAt": None}}, now=100.0)
    assert snap.left_s == 2400 and snap.used_s == 0 and snap.resets_at == 100.0 + 86400
    # Some quota used but no reset time: not understood.
    assert parse_usage({"zeroGpu": {"base": 2400, "current": 2000, "resetsAt": None}}) is None


def _quota(left, fetch_calls, fail=False, **kw):
    def fetch(token):
        fetch_calls.append(token)
        if fail:
            raise RuntimeError("HTTP 401")
        import time

        return QuotaSnapshot(2400, left, time.time() + 3600, time.time())

    return HubQuota("tok", reserve_seconds=180, fetch=fetch, **kw)


def test_wait_uses_real_quota_and_reserve():
    calls = []
    q = _quota(left=600, fetch_calls=calls)
    assert q.wait_needed(30) == 0  # 600 - 180 reserve >= 30
    q.record(400)  # local spend since the fetch: 403 s with overhead -> 197 left
    assert q.wait_needed(30) > 3600  # would dip into the reserve: wait for the reset (+60 s)
    assert len(calls) == 1  # cached for max_age; the record() adjustment is local
    assert q.refresh() is not None and len(calls) == 2  # refresh refetches and resets the spend
    assert q.wait_needed(30) == 0


def test_falls_back_when_hub_unreadable():
    calls, fallback = [], FakeFallback()
    q = _quota(left=600, fetch_calls=calls, fail=True, fallback=fallback)
    assert q.snapshot() is None and q.wait_needed(30) == 42.0 and q.used() == 7.0 and q.limit == 2160
    q.snapshot()
    assert len(calls) == 1  # failures back off instead of hammering the Hub
    q.record(10)
    assert fallback.recorded == [10]


def test_no_token_means_unknown():
    assert HubQuota(None, 180).snapshot() is None

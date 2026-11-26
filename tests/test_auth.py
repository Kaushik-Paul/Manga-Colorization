import pytest

from main import auth


@pytest.fixture
def password(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "correct horse")
    return "correct horse"


def test_fails_closed_without_password(monkeypatch):
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    assert not auth.configured()
    assert not auth.check_password("")
    assert not auth.check_password("anything")
    assert not auth.verify_session(auth.issue_session())
    assert auth.internal_key() == ""
    assert not auth.verify_internal("")


def test_password_check(password):
    assert auth.check_password(password)
    assert not auth.check_password(password + " ")
    assert not auth.check_password("")


def test_session_round_trip_and_expiry(password):
    now = 1_800_000_000
    token = auth.issue_session(now)
    assert password not in token
    assert auth.verify_session(token, now + 60)
    assert auth.verify_session(token, now + auth.SESSION_DAYS * 86400 - 1)
    assert not auth.verify_session(token, now + auth.SESSION_DAYS * 86400 + 1)
    assert not auth.verify_session(token, now - 3600)  # issued in the future


@pytest.mark.parametrize("bad", [None, "", "v1", "v1.x.y", "v2.1.abc", 123])
def test_malformed_tokens(password, bad):
    assert not auth.verify_session(bad)


def test_tampered_token(password):
    version, issued, sig = auth.issue_session(1_800_000_000).split(".")
    assert not auth.verify_session(f"{version}.{int(issued) + 1}.{sig}", 1_800_000_100)


def test_password_change_revokes_sessions_and_internal_key(password, monkeypatch):
    token, key = auth.issue_session(), auth.internal_key()
    assert auth.verify_session(token) and auth.verify_internal(key)
    monkeypatch.setenv("APP_PASSWORD", "new password")
    assert not auth.verify_session(token)
    assert not auth.verify_internal(key)


def test_limiter_locks_after_failures():
    limiter = auth.LoginLimiter(max_failures=3, window=60, lockout=30)
    for t in range(3):
        assert limiter.retry_after("ip", now=t) == 0
        limiter.record("ip", success=False, now=t)
    assert limiter.retry_after("ip", now=3) == pytest.approx(29)
    assert limiter.retry_after("other", now=3) == 0
    assert limiter.retry_after("ip", now=40) == 0
    limiter.record("ip", success=False, now=41)
    limiter.record("ip", success=True, now=42)
    assert limiter.retry_after("ip", now=42) == 0

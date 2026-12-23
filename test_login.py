"""Tests for login.py."""

import logging
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import bcrypt
import pytest

import login
from login import (
    INVALID_CREDENTIALS,
    TOO_MANY_ATTEMPTS,
    UNAVAILABLE,
    InMemoryRateLimiter,
    LoginResult,
    RateLimiterError,
    User,
    UserRepositoryError,
    hash_password,
    validate_login,
)

EMAIL = "alice@example.com"
PASSWORD = "correct horse battery staple"
IP = "203.0.113.7"
PASSWORD_HASH = hash_password(PASSWORD)


class FakeRepo:
    def __init__(self, users: dict[str, User] | None = None) -> None:
        self.users = users or {EMAIL: User(1, PASSWORD_HASH)}

    def get_by_email(self, email: str) -> User | None:
        return self.users.get(email)


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def limiter(clock: Clock) -> InMemoryRateLimiter:
    return InMemoryRateLimiter(clock=clock)


@pytest.fixture
def repo() -> FakeRepo:
    return FakeRepo()


@pytest.fixture
def fast_bcrypt(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Make every password wrong without the cost of real hashing."""
    check = Mock(return_value=False)
    monkeypatch.setattr(login.bcrypt, "checkpw", check)
    return check


@pytest.mark.parametrize("email", [EMAIL, "  ALICE@Example.COM "])
def test_successful_login(email, repo, limiter):
    result = validate_login(email, PASSWORD, IP, repo, limiter)
    assert result == LoginResult(True, "Login successful", 1)


def test_hash_password_uses_cost_12():
    assert PASSWORD_HASH.startswith("$2b$12$")
    assert bcrypt.checkpw(PASSWORD.encode(), PASSWORD_HASH.encode())


@pytest.mark.parametrize("password", ["wrong", PASSWORD + " "])
def test_incorrect_password(password, repo, limiter):
    result = validate_login(EMAIL, password, IP, repo, limiter)
    assert result == LoginResult(False, INVALID_CREDENTIALS)


def test_unrecognised_email_still_runs_bcrypt(repo, limiter, fast_bcrypt):
    result = validate_login("bob@example.com", PASSWORD, IP, repo, limiter)
    assert result == LoginResult(False, INVALID_CREDENTIALS)
    fast_bcrypt.assert_called_once_with(PASSWORD.encode(), login._DUMMY_HASH)


@pytest.mark.parametrize("stored", ["not-a-hash", None])
def test_corrupt_stored_hash(stored, limiter):
    repo = FakeRepo({EMAIL: User(1, stored)})
    result = validate_login(EMAIL, PASSWORD, IP, repo, limiter)
    assert result == LoginResult(False, INVALID_CREDENTIALS)


@pytest.mark.parametrize(
    "email, password, client_ip",
    [
        (None, PASSWORD, IP),
        ("", PASSWORD, IP),
        (123, PASSWORD, IP),
        ("no-at-sign", PASSWORD, IP),
        ("a@b", PASSWORD, IP),
        ("a..b@example.com", PASSWORD, IP),
        ("\u212aate@example.com", PASSWORD, IP),  # Kelvin sign
        ("a" * 243 + "@example.com", PASSWORD, IP),  # 255 characters
        (EMAIL, None, IP),
        (EMAIL, "", IP),
        (EMAIL, b"bytes", IP),
        (EMAIL, "\ud800", IP),
        (EMAIL, PASSWORD, None),
        (EMAIL, PASSWORD, ""),
        (EMAIL, PASSWORD, 42),
        (EMAIL, PASSWORD, "1.2.3.4\nforged log line"),
    ],
)
def test_invalid_inputs(email, password, client_ip, limiter):
    repo = Mock()
    result = validate_login(email, password, client_ip, repo, limiter)
    assert result == LoginResult(False, INVALID_CREDENTIALS)
    repo.get_by_email.assert_not_called()


def test_254_character_email_is_accepted():
    email = "a" * 242 + "@example.com"
    assert len(email) == 254
    assert login._normalise_email(email) == email


@pytest.mark.parametrize("password", ["a" * 73, "é" * 37])
def test_long_password_rejected(password, limiter, fast_bcrypt):
    repo = Mock()
    result = validate_login(EMAIL, password, IP, repo, limiter)
    assert not result.success
    fast_bcrypt.assert_not_called()
    with pytest.raises(ValueError):
        hash_password(password)


def test_72_byte_password_accepted(limiter):
    password = "é" * 36
    repo = FakeRepo({EMAIL: User(1, hash_password(password))})
    assert validate_login(EMAIL, password, IP, repo, limiter).success


def test_email_limit_and_expiry(repo, limiter, clock, monkeypatch):
    with monkeypatch.context() as patch:
        check = Mock(return_value=False)
        patch.setattr(login.bcrypt, "checkpw", check)
        for _ in range(5):
            result = validate_login(EMAIL, "wrong", IP, repo, limiter)
            assert result.message == INVALID_CREDENTIALS
        result = validate_login(EMAIL, PASSWORD, IP, repo, limiter)
        assert result.message == TOO_MANY_ATTEMPTS
        assert check.call_count == 5

    clock.now += 15 * 60
    assert validate_login(EMAIL, PASSWORD, IP, repo, limiter).success


def test_ip_limit(repo, limiter, fast_bcrypt):
    for number in range(20):
        validate_login(f"u{number}@example.com", "x", IP, repo, limiter)
    result = validate_login("new@example.com", "x", IP, repo, limiter)
    assert result.message == TOO_MANY_ATTEMPTS
    assert fast_bcrypt.call_count == 20

    other = validate_login(
        "new@example.com", "x", "198.51.100.1", repo, limiter
    )
    assert other.message == INVALID_CREDENTIALS


def test_success_resets_email_counter(repo, limiter):
    for _ in range(2):
        for _ in range(4):
            validate_login(EMAIL, "wrong", IP, repo, limiter)
        assert validate_login(EMAIL, PASSWORD, IP, repo, limiter).success


def test_successes_do_not_count_against_ip(repo):
    limiter = InMemoryRateLimiter(ip_limit=1)
    for _ in range(3):
        assert validate_login(EMAIL, PASSWORD, IP, repo, limiter).success


def test_limit_holds_under_concurrency(limiter):
    with ThreadPoolExecutor(max_workers=50) as pool:
        attempts = list(
            pool.map(lambda _: limiter.acquire(EMAIL, IP), range(200))
        )
    assert sum(attempt is not None for attempt in attempts) == 5


def test_idle_keys_are_discarded(limiter, clock):
    limiter.acquire("old@example.com", IP)
    clock.now += 15 * 60
    limiter.acquire(EMAIL, "198.51.100.1")
    assert ("email", "old@example.com") not in limiter._entries


@pytest.mark.parametrize(
    "error", [UserRepositoryError, ConnectionError, TimeoutError]
)
def test_database_problem_rejects_and_is_not_counted(error):
    repo = Mock()
    repo.get_by_email.side_effect = error("db down")
    limiter = InMemoryRateLimiter(email_limit=1)
    for _ in range(2):
        result = validate_login(EMAIL, PASSWORD, IP, repo, limiter)
        assert result == LoginResult(False, UNAVAILABLE)


@pytest.mark.parametrize("method", ["acquire", "succeed"])
def test_rate_limiter_problem_rejects(method, repo):
    limiter = Mock(wraps=InMemoryRateLimiter())
    getattr(limiter, method).side_effect = RateLimiterError("store down")
    result = validate_login(EMAIL, PASSWORD, IP, repo, limiter)
    assert result == LoginResult(False, UNAVAILABLE)


def test_database_and_cancel_both_fail():
    repo, limiter = Mock(), Mock()
    repo.get_by_email.side_effect = UserRepositoryError
    limiter.cancel.side_effect = RateLimiterError
    result = validate_login(EMAIL, PASSWORD, IP, repo, limiter)
    assert result == LoginResult(False, UNAVAILABLE)


def test_failures_are_logged_without_secrets(limiter, caplog):
    secret = "s3cret-Passw0rd"
    broken = Mock()
    broken.get_by_email.side_effect = UserRepositoryError(PASSWORD_HASH)
    with caplog.at_level(logging.WARNING):
        validate_login(EMAIL, secret, IP, FakeRepo(), limiter)
        validate_login(secret, secret, IP, FakeRepo(), limiter)
        validate_login(EMAIL, secret, IP, broken, limiter)
    assert len(caplog.records) == 3
    assert caplog.text.count(f"ip={IP}") == 3
    assert caplog.text.count("time=") == 3
    assert secret not in caplog.text
    assert PASSWORD_HASH not in caplog.text
    assert PASSWORD_HASH not in repr(User(1, PASSWORD_HASH))

"""Login validation with bcrypt password checks and rate limiting."""

from __future__ import annotations

import ipaddress
import itertools
import logging
import re
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

import bcrypt

logger = logging.getLogger(__name__)

BCRYPT_COST = 12
MAX_PASSWORD_BYTES = 72
MAX_EMAIL_LENGTH = 254

INVALID_CREDENTIALS = "Invalid email or password"
TOO_MANY_ATTEMPTS = "Too many login attempts. Please try again later."
UNAVAILABLE = "Login is temporarily unavailable. Please try again later."
SUCCESS = "Login successful"

_EMAIL_RE = re.compile(
    r"[a-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
    r"@(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])"
)

# Compared against when there is no usable stored hash, so that an unknown
# email costs the same bcrypt work as a known one. Built once, at import.
_DUMMY_HASH = bcrypt.hashpw(
    secrets.token_urlsafe(32).encode(), bcrypt.gensalt(BCRYPT_COST)
)


class UserRepositoryError(Exception):
    """Raised by a user repository that cannot reach its database."""


class RateLimiterError(Exception):
    """Raised by a rate limiter that cannot reach its store."""


# OSError includes ConnectionError and TimeoutError.
_REPO_ERRORS = (UserRepositoryError, OSError)
_LIMITER_ERRORS = (RateLimiterError, OSError)


@dataclass(frozen=True)
class User:
    """A stored user. The hash is left out of repr() to keep it from logs."""

    user_id: int
    password_hash: str | bytes = field(repr=False)


@dataclass(frozen=True)
class LoginResult:
    """Outcome of a login attempt. ``user_id`` is None unless successful."""

    success: bool
    message: str
    user_id: int | None = None


@dataclass(frozen=True)
class Attempt:
    """A slot reserved in the rate limiter for one login attempt."""

    email: str
    client_ip: str
    token: int


class UserRepository(Protocol):
    """Read access to stored users."""

    def get_by_email(self, email: str) -> User | None:
        """Return the user with this lower-case email, or None."""


class RateLimiter(Protocol):
    """Limits failed logins per email and per client IP."""

    def acquire(self, email: str, client_ip: str) -> Attempt | None:
        """Atomically check both limits and count this attempt.

        Return None, counting nothing, if either limit has been reached.
        """

    def succeed(self, attempt: Attempt) -> None:
        """Reset the email's counter and uncount the attempt for the IP."""

    def cancel(self, attempt: Attempt) -> None:
        """Uncount an attempt whose password was never judged."""


class InMemoryRateLimiter:
    """Thread-safe sliding-window limiter, for testing and single processes.

    Each attempt is counted before the password is checked. This stops
    parallel requests from all passing the check before any has failed.
    """

    def __init__(
        self,
        email_limit: int = 5,
        ip_limit: int = 20,
        window_seconds: float = 15 * 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._email_limit = email_limit
        self._ip_limit = ip_limit
        self._window = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._tokens = itertools.count()
        # key -> {token: time}, in insertion (and so time) order
        self._entries: dict[tuple[str, str], dict[int, float]] = {}
        # (time, key) pairs, oldest first, used to discard idle keys
        self._expiry: deque[tuple[float, tuple[str, str]]] = deque()

    def _count(self, key: tuple[str, str], cutoff: float) -> int:
        entries = self._entries.get(key, {})
        while entries and next(iter(entries.values())) <= cutoff:
            del entries[next(iter(entries))]
        if not entries:
            self._entries.pop(key, None)
        return len(entries)

    def acquire(self, email: str, client_ip: str) -> Attempt | None:
        """Reserve a slot, or return None if a limit has been reached."""
        email_key, ip_key = ("email", email), ("ip", client_ip)
        with self._lock:
            now = self._clock()
            cutoff = now - self._window
            while self._expiry and self._expiry[0][0] <= cutoff:
                self._count(self._expiry.popleft()[1], cutoff)
            if (
                self._count(email_key, cutoff) >= self._email_limit
                or self._count(ip_key, cutoff) >= self._ip_limit
            ):
                return None
            token = next(self._tokens)
            for key in (email_key, ip_key):
                self._entries.setdefault(key, {})[token] = now
                self._expiry.append((now, key))
            return Attempt(email, client_ip, token)

    def succeed(self, attempt: Attempt) -> None:
        """Clear the email's counter and remove this attempt from the IP."""
        with self._lock:
            self._entries.pop(("email", attempt.email), None)
            self._remove(("ip", attempt.client_ip), attempt.token)

    def cancel(self, attempt: Attempt) -> None:
        """Remove this attempt from both counters."""
        with self._lock:
            self._remove(("email", attempt.email), attempt.token)
            self._remove(("ip", attempt.client_ip), attempt.token)

    def _remove(self, key: tuple[str, str], token: int) -> None:
        entries = self._entries.get(key)
        if entries is not None:
            entries.pop(token, None)
            if not entries:
                del self._entries[key]


def _password_bytes(password: object) -> bytes | None:
    """Return the password as UTF-8, or None if it is not acceptable."""
    if not isinstance(password, str) or not password:
        return None
    try:
        encoded = password.encode("utf-8")
    except UnicodeEncodeError:  # e.g. a lone surrogate
        return None
    return encoded if len(encoded) <= MAX_PASSWORD_BYTES else None


def _normalise_email(email: object) -> str | None:
    """Return the trimmed, lower-case email, or None if it is invalid."""
    if not isinstance(email, str):
        return None
    email = email.strip()
    # Check ASCII first: lower() turns some non-ASCII characters into ASCII.
    if len(email) > MAX_EMAIL_LENGTH or not email.isascii():
        return None
    email = email.lower()
    return email if _EMAIL_RE.fullmatch(email) else None


def _normalise_ip(client_ip: object) -> str | None:
    """Return the IP address in one standard form, or None if invalid."""
    if not isinstance(client_ip, str):
        return None
    try:
        address = ipaddress.ip_address(client_ip)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return str(address.ipv4_mapped)
    return str(address)


def hash_password(password: str) -> str:
    """Hash a new user's password with bcrypt at cost 12.

    Args:
        password: A non-empty string of at most 72 bytes in UTF-8.

    Returns:
        The bcrypt hash as a string, ready to store.

    Raises:
        ValueError: If the password is not acceptable.
    """
    encoded = _password_bytes(password)
    if encoded is None:
        raise ValueError("Password must be a non-empty string of <= 72 bytes")
    return bcrypt.hashpw(encoded, bcrypt.gensalt(BCRYPT_COST)).decode("ascii")


def _password_matches(password: bytes, user: User | None) -> bool:
    """Check a password, doing one bcrypt comparison even with no user."""
    if user is not None:
        try:
            stored = user.password_hash
            if isinstance(stored, str):
                stored = stored.encode("ascii")
            return bcrypt.checkpw(password, stored)
        except (ValueError, TypeError, AttributeError) as error:
            logger.error(
                "Unusable password hash for user_id=%s (%s)",
                user.user_id,
                type(error).__name__,
            )
    bcrypt.checkpw(password, _DUMMY_HASH)
    return False


def _reject(
    message: str, reason: str, ip: str | None, error: Exception | None = None
) -> LoginResult:
    """Log a failed login and build its result.

    Only fixed text, the validated IP and the exception's type are logged.
    Exception messages and user input could contain secrets.
    """
    logger.warning(
        "Failed login: time=%s ip=%s reason=%s error=%s",
        datetime.now(timezone.utc).isoformat(),
        ip or "<invalid>",
        reason,
        type(error).__name__ if error else "-",
    )
    return LoginResult(False, message)


def validate_login(
    email: object,
    password: object,
    client_ip: object,
    user_repo: UserRepository,
    rate_limiter: RateLimiter,
) -> LoginResult:
    """Validate a user's login.

    The first three arguments are typed ``object`` because they come from
    an untrusted request and are checked here.

    Args:
        email: Email address; surrounding space and case are ignored.
        password: Password, used exactly as given (at most 72 UTF-8 bytes).
        client_ip: IPv4 or IPv6 address of the client.
        user_repo: Provides ``get_by_email()``. It should raise
            UserRepositoryError or OSError if the database fails.
        rate_limiter: Provides ``acquire()``, ``succeed()`` and
            ``cancel()``. It should raise RateLimiterError or OSError if
            its store fails.

    Returns:
        A LoginResult. On success, ``success`` is True and ``user_id`` is
        set. Otherwise ``success`` is False, ``user_id`` is None and
        ``message`` is safe to show to the user.
    """
    ip = _normalise_ip(client_ip)
    normalised = _normalise_email(email)
    encoded = _password_bytes(password)
    if ip is None or normalised is None or encoded is None:
        return _reject(INVALID_CREDENTIALS, "invalid_input", ip)

    try:
        attempt = rate_limiter.acquire(normalised, ip)
    except _LIMITER_ERRORS as error:
        return _reject(UNAVAILABLE, "rate_limiter_error", ip, error)
    if attempt is None:
        return _reject(TOO_MANY_ATTEMPTS, "rate_limited", ip)

    try:
        user = user_repo.get_by_email(normalised)
    except _REPO_ERRORS as error:
        try:
            rate_limiter.cancel(attempt)
        except _LIMITER_ERRORS as cancel_error:
            logger.error(
                "Could not cancel attempt (%s)", type(cancel_error).__name__
            )
        return _reject(UNAVAILABLE, "database_error", ip, error)

    if not _password_matches(encoded, user) or user is None:
        return _reject(INVALID_CREDENTIALS, "bad_credentials", ip)

    try:
        rate_limiter.succeed(attempt)
    except _LIMITER_ERRORS as error:
        return _reject(UNAVAILABLE, "rate_limiter_error", ip, error)
    return LoginResult(True, SUCCESS, user.user_id)

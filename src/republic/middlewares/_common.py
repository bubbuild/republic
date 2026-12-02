"""Internal helpers and local rejection errors for built-in Republic middlewares."""

from __future__ import annotations

import importlib
import math
import time
from collections.abc import Collection, Mapping
from email.utils import parsedate_to_datetime
from typing import Any

from republic.errors import RepublicError
from republic.events import CallEvent, Retry, UsageDelta
from republic.providers import Call

__all__ = [
    "CircuitBreakerOpenError",
    "ConcurrencyLimitError",
    "MiddlewareError",
    "RateLimitError",
    "ReplayError",
    "applies_to",
    "is_output_event",
    "normalize_operations",
    "parse_retry_after",
    "require_extra",
]


class MiddlewareError(RepublicError):
    """Base class for local rejections raised by a middleware."""


class ConcurrencyLimitError(MiddlewareError):
    """Raised when a concurrency limiter rejects a call due to queue limit or timeout."""


class RateLimitError(MiddlewareError):
    """Raised when a rate limiter or shared cooldown rejects a call."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class CircuitBreakerOpenError(MiddlewareError):
    """Raised when a circuit breaker is open and fast-failing calls."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ReplayError(MiddlewareError):
    """Raised when a replay middleware cannot match or decode a recorded call."""


def normalize_operations(operations: Collection[str] | None) -> frozenset[str] | None:
    """Normalize an optional collection of operation names into an immutable set."""
    return frozenset(operations) if operations is not None else None


def applies_to(operations: frozenset[str] | None, call: Call) -> bool:
    """Return True when a middleware configured for ``operations`` applies to ``call``."""
    return operations is None or call.operation in operations


def is_output_event(event: CallEvent) -> bool:
    """Return True for meaningful model output or completion events, ignoring retries and usage-only updates."""
    return not isinstance(event, (Retry, UsageDelta))


def require_extra(module_name: str, extra: str, *, feature: str | None = None) -> Any:
    """Lazily import an optional dependency or raise an actionable ImportError."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        target = feature or module_name
        raise ImportError(
            f"{target} requires the {extra!r} optional dependency. Install it with: pip install 'republic[{extra}]'"
        ) from exc


def parse_retry_after(headers: Mapping[str, str], *, now: float | None = None) -> float | None:
    """Parse ``Retry-After-Ms`` or ``Retry-After`` (seconds or HTTP-date) into a nonnegative delay."""
    lowered = {key.lower(): raw.strip() for key, raw in headers.items()}
    for name, divisor in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = lowered.get(name)
        if not value:
            continue
        try:
            seconds = float(value) / divisor
        except ValueError:
            if name != "retry-after":
                continue
            try:
                retry_at = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                continue
            current = time.time() if now is None else now
            return max(0.0, retry_at.timestamp() - current)
        if math.isfinite(seconds):
            return max(0.0, seconds)
    return None

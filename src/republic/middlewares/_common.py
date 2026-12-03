"""Internal helpers shared by Republic middlewares."""

from __future__ import annotations

import importlib
import math
import time
from collections.abc import Collection, Mapping
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any

from republic.errors import RepublicError

if TYPE_CHECKING:
    from republic.providers import Call

__all__ = [
    "MiddlewareError",
    "RateLimitError",
    "applies_to",
    "normalize_operations",
    "parse_retry_after",
    "require_extra",
]


class MiddlewareError(RepublicError):
    """Base class for local rejections raised by a middleware."""


class RateLimitError(MiddlewareError):
    """Raised when a rate limiter or shared cooldown rejects a call."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def normalize_operations(operations: Collection[str] | None) -> frozenset[str] | None:
    """Normalize an optional collection of operation names, rejecting bare strings."""
    if operations is None:
        return None
    if isinstance(operations, (str, bytes)):
        raise TypeError("operations must be a collection of operation names, not a string")
    return frozenset(operations)


def applies_to(operations: frozenset[str] | None, call: Call) -> bool:
    """Return True when a middleware configured for ``operations`` applies to ``call``."""
    return operations is None or call.operation in operations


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

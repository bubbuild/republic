"""Built-in provider middlewares for Republic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ._common import MiddlewareError
from .retry import RetryMiddleware, default_retry_predicate

_MIDDLEWARES: dict[str, type[Any]] = {
    "retry": RetryMiddleware,
}

ALL_MIDDLEWARES: Sequence[type[Any]] = tuple(_MIDDLEWARES.values())


def get_middleware(name: str) -> type[Any]:
    """Return a built-in middleware class by its registered name."""
    normalized = name.strip().lower().replace("_", "-")
    try:
        return _MIDDLEWARES[normalized]
    except KeyError:
        allowed = ", ".join(_MIDDLEWARES)
        raise ValueError(f"Middleware {name!r} not found. Allowed middlewares: {allowed}") from None


__all__ = [
    "ALL_MIDDLEWARES",
    "MiddlewareError",
    "RetryMiddleware",
    "default_retry_predicate",
    "get_middleware",
]

"""Configurable retry middleware for Republic provider calls."""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import AsyncGenerator, Callable, Collection
from typing import TYPE_CHECKING

import httpx2

from republic.errors import APIConnectionError, APIStatusError, APITimeoutError
from republic.events import CallEvent, Retry
from republic.middlewares._common import applies_to, normalize_operations, parse_retry_after

if TYPE_CHECKING:
    from republic.providers import Call

__all__ = ["RetryMiddleware", "default_retry_predicate"]


def default_retry_predicate(error: Exception) -> bool:
    """Return True for transient upstream errors before a response stream has opened."""
    if getattr(error, "_after_response", False):
        return False
    if isinstance(error, APIStatusError):
        return error.status_code in {408, 409, 429} or error.status_code >= 500
    if isinstance(error, APITimeoutError):
        return True
    if isinstance(error, APIConnectionError):
        cause = error.__cause__
        return cause is None or isinstance(
            cause, (httpx2.TimeoutException, httpx2.NetworkError, httpx2.RemoteProtocolError)
        )
    return False


class RetryMiddleware:
    """Retry failed calls before any non-retry event is emitted, yielding ``Retry`` events."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        retry_delay: float = 0.5,
        max_retry_delay: float = 60.0,
        retry_predicate: Callable[[Exception], bool] | None = None,
        backoff: Callable[[int, Exception], float] | None = None,
        operations: Collection[str] | None = None,
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            for value in (retry_delay, max_retry_delay)
        ):
            raise ValueError("Retry delays must be finite and nonnegative")

        self.max_retries = max_retries
        self.retry_delay = float(retry_delay)
        self.max_retry_delay = float(max_retry_delay)
        self._retry_predicate = default_retry_predicate if retry_predicate is None else retry_predicate
        self._backoff = backoff
        self.operations = normalize_operations(operations)

    def _compute_delay(self, attempt: int, error: Exception) -> float:
        if self._backoff is not None:
            delay = float(self._backoff(attempt, error))
            if not math.isfinite(delay) or delay < 0:
                raise ValueError("Retry backoff must return a finite nonnegative number")
            return min(delay, self.max_retry_delay)

        delay = parse_retry_after(error.headers) if isinstance(error, APIStatusError) else None
        if delay is None:
            delay = min(self.max_retry_delay, self.retry_delay * 2 ** min(attempt - 1, 30))
            delay *= random.uniform(0.75, 1)  # noqa: S311 - retry jitter, not cryptography
        return min(delay, self.max_retry_delay)

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self.operations, call):
            async for event in call.events:
                yield event
            return

        events = call.events
        committed = False
        attempt = 0
        while True:
            retry_error: Exception | None = None
            try:
                async for event in events:
                    if not isinstance(event, Retry):
                        committed = True
                    yield event
            except Exception as error:
                if committed or attempt >= self.max_retries or not self._retry_predicate(error):
                    raise
                retry_error = error
            else:
                return
            finally:
                await events.aclose()

            attempt += 1
            delay = self._compute_delay(attempt, retry_error)
            yield Retry(retry_error, attempt, delay)
            await asyncio.sleep(delay)
            events = call.open()

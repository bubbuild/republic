"""Pace logical provider calls and share upstream rate-limit cooldowns."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncGenerator, Callable, Collection
from typing import TYPE_CHECKING

from republic.errors import APIStatusError
from republic.events import CallEvent, Retry
from republic.middlewares._common import (
    RateLimitError,
    applies_to,
    normalize_operations,
    parse_retry_after,
    require_extra,
)
from republic.providers import Call

if TYPE_CHECKING:
    from aiolimiter import AsyncLimiter

__all__ = ["RateLimitMiddleware"]


class RateLimitMiddleware:
    """Pace logical calls and share 429 cooldowns within one instance and event loop."""

    def __init__(
        self,
        max_rate: float,
        time_period: float = 60.0,
        *,
        wait: bool = True,
        max_wait: float | None = None,
        cooldown_on_429: bool = True,
        default_cooldown: float = 1.0,
        max_cooldown: float = 60.0,
        operations: Collection[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.operations = normalize_operations(operations)
        _validate_limit("max_rate", max_rate)
        _validate_limit("time_period", time_period)
        if max_wait is not None:
            _validate_limit("max_wait", max_wait)
        _validate_limit("default_cooldown", default_cooldown, allow_zero=True)
        _validate_limit("max_cooldown", max_cooldown, allow_zero=True)

        aiolimiter = require_extra("aiolimiter", "rate-limit", feature="RateLimitMiddleware")
        # A logical call costs one token. Keep the same rate if a period allows less than one call.
        if max_rate < 1:
            time_period /= max_rate
            max_rate = 1.0
        self._limiter: AsyncLimiter = aiolimiter.AsyncLimiter(max_rate, time_period)
        self.wait = wait
        self.max_wait = max_wait
        self.cooldown_on_429 = cooldown_on_429
        self.default_cooldown = default_cooldown
        self.max_cooldown = max_cooldown
        self._clock = clock
        self._cooldown_until = -math.inf

    @property
    def cooldown_remaining(self) -> float:
        """Seconds remaining in the shared upstream cooldown."""
        return max(0.0, self._cooldown_until - self._clock())

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self.operations, call):
            async for event in call.stream():
                yield event
            return

        deadline = None if self.max_wait is None else asyncio.get_running_loop().time() + self.max_wait
        await self._wait_for_cooldown(deadline)
        await self._acquire(deadline)
        # An in-flight call can see a 429 while this call waits for capacity.
        await self._wait_for_cooldown(deadline)

        try:
            async for event in call.stream():
                if (
                    self.cooldown_on_429
                    and isinstance(event, Retry)
                    and isinstance(event.error, APIStatusError)
                    and event.error.status_code == 429
                ):
                    self._extend_cooldown(event.error, event.delay)
                yield event
        except APIStatusError as exc:
            if self.cooldown_on_429 and exc.status_code == 429:
                self._extend_cooldown(exc)
            raise

    async def _wait_for_cooldown(self, deadline: float | None) -> None:
        while (remaining := self.cooldown_remaining) > 0:
            if not self.wait or (deadline is not None and deadline - asyncio.get_running_loop().time() < remaining):
                raise RateLimitError("Upstream rate-limit cooldown is active", retry_after=remaining)
            await asyncio.sleep(remaining)

    async def _acquire(self, deadline: float | None) -> None:
        limiter = self._limiter
        if not self.wait:
            if not limiter.has_capacity():
                # At most one token needs to refill, assuming no other calls arrive first.
                raise RateLimitError(
                    "Rate limit capacity exhausted", retry_after=limiter.time_period / limiter.max_rate
                )
            await limiter.acquire()
        elif deadline is None:
            await limiter.acquire()
        else:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise RateLimitError("Timed out waiting for rate limit capacity")
            try:
                async with asyncio.timeout(remaining):
                    await limiter.acquire()
            except TimeoutError as exc:
                raise RateLimitError("Timed out waiting for rate limit capacity") from exc

    def _extend_cooldown(self, error: APIStatusError, retry_delay: float = 0.0) -> None:
        delay = parse_retry_after(error.headers)
        if delay is None:
            delay = retry_delay if retry_delay > 0 else self.default_cooldown
        delay = min(self.max_cooldown, max(0.0, delay))
        self._cooldown_until = max(self._cooldown_until, self._clock() + delay)


def _validate_limit(name: str, value: float, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        constraint = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {constraint} number")

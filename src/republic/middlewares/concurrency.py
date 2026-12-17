"""Limit concurrent Republic calls, with optional queue bounds."""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from collections.abc import AsyncGenerator, Collection
from contextlib import aclosing, suppress

from republic.errors import ConcurrencyLimitError
from republic.events import CallEvent
from republic.middlewares._common import applies_to, normalize_operations
from republic.providers import Call

__all__ = ["ConcurrencyMiddleware"]


class ConcurrencyMiddleware:
    """Limit concurrent calls across models that share this instance."""

    def __init__(
        self,
        max_concurrency: int,
        *,
        max_waiting: int | None = None,
        wait_timeout: float | None = None,
        operations: Collection[str] | None = None,
    ) -> None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if max_waiting is not None and (
            isinstance(max_waiting, bool) or not isinstance(max_waiting, int) or max_waiting < 0
        ):
            raise ValueError("max_waiting must be a nonnegative integer or None")
        if wait_timeout is not None and (
            isinstance(wait_timeout, bool)
            or not isinstance(wait_timeout, (int, float))
            or not 0 < wait_timeout <= sys.float_info.max
        ):
            raise ValueError("wait_timeout must be a finite positive number or None")
        self.operations = normalize_operations(operations)
        self._max_concurrency = max_concurrency
        self._max_waiting = max_waiting
        self._wait_timeout = wait_timeout
        self._in_flight = 0
        self._waiters: deque[asyncio.Future[None]] = deque()

    @property
    def max_concurrency(self) -> int:
        """The maximum number of calls allowed in flight."""
        return self._max_concurrency

    @property
    def in_flight(self) -> int:
        """Slots currently held by active or woken calls."""
        return self._in_flight

    @property
    def waiting(self) -> int:
        """Calls currently queued waiting for a slot."""
        return len(self._waiters)

    def _release(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return
        self._in_flight -= 1

    async def _acquire(self) -> None:
        if self._in_flight < self._max_concurrency and not self._waiters:
            self._in_flight += 1
            return

        if self._max_waiting is not None and len(self._waiters) >= self._max_waiting:
            raise ConcurrencyLimitError("Concurrency limit queue is full")

        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        try:
            async with asyncio.timeout(self._wait_timeout):
                await waiter
        except TimeoutError as exc:
            self._cancel_waiter(waiter)
            raise ConcurrencyLimitError("Timed out waiting for a concurrency slot") from exc
        except BaseException:
            self._cancel_waiter(waiter)
            raise

    def _cancel_waiter(self, waiter: asyncio.Future[None]) -> None:
        if waiter.done() and not waiter.cancelled():
            self._release()
        else:
            with suppress(ValueError):
                self._waiters.remove(waiter)

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self.operations, call):
            async with aclosing(call.stream()) as events:
                async for event in events:
                    yield event
            return

        await self._acquire()
        try:
            async with aclosing(call.stream()) as events:
                async for event in events:
                    yield event
        finally:
            self._release()

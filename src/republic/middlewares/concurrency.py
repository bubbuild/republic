"""Limit concurrent Republic calls, with optional queue bounds."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncGenerator, Callable, Collection
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from republic.events import CallEvent
from republic.middlewares._common import ConcurrencyLimitError, applies_to, normalize_operations, require_extra
from republic.providers import Call

if TYPE_CHECKING:
    import anyio

__all__ = ["ConcurrencyLimitMiddleware"]


@dataclass
class _LoopState:
    limiter: anyio.CapacityLimiter
    queue: asyncio.Lock | None = None
    in_flight: int = 0
    waiting: int = 0


class ConcurrencyLimitMiddleware:
    """Limit calls across models that share this instance on the same event loop."""

    def __init__(
        self,
        max_concurrency: int,
        *,
        max_waiting: int | None = None,
        queue_timeout: float | None = None,
        operations: Collection[str] | None = None,
    ) -> None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if max_waiting is not None and (
            isinstance(max_waiting, bool) or not isinstance(max_waiting, int) or max_waiting < 0
        ):
            raise ValueError("max_waiting must be a nonnegative integer or None")
        if queue_timeout is not None and (
            isinstance(queue_timeout, bool)
            or not isinstance(queue_timeout, (int, float))
            or not 0 < queue_timeout <= sys.float_info.max
        ):
            raise ValueError("queue_timeout must be a finite positive number or None")
        self.operations = normalize_operations(operations)
        anyio_module = require_extra("anyio", "concurrency", feature="ConcurrencyLimitMiddleware")
        self._new_limiter: Callable[[int], anyio.CapacityLimiter] = anyio_module.CapacityLimiter
        self._would_block: type[anyio.WouldBlock] = anyio_module.WouldBlock
        self._max_concurrency = max_concurrency
        self._max_waiting = max_waiting
        self._queue_timeout = queue_timeout
        self._states: WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopState] = WeakKeyDictionary()
        self._states_lock = Lock()

    @property
    def max_concurrency(self) -> int:
        """The maximum number of calls allowed in flight per event loop."""
        return self._max_concurrency

    @property
    def in_flight(self) -> int:
        """Slots held on the running event loop, or zero outside a loop."""
        state = self._current_state()
        return state.in_flight if state is not None else 0

    @property
    def waiting(self) -> int:
        """Calls waiting on the running event loop, or zero outside a loop."""
        state = self._current_state()
        return state.waiting if state is not None else 0

    def _current_state(self) -> _LoopState | None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        with self._states_lock:
            return self._states.get(loop)

    async def _acquire(self, state: _LoopState, token: object) -> None:
        # Reserve enough slots for already-queued callers before admitting a newcomer.
        if state.waiting == 0 or state.in_flight + state.waiting < self._max_concurrency:
            try:
                state.limiter.acquire_on_behalf_of_nowait(token)
            except self._would_block:
                pass
            else:
                return

        if self._max_waiting is not None and state.waiting >= self._max_waiting:
            raise ConcurrencyLimitError("Concurrency limit queue is full")

        # Older supported AnyIO releases notify a waiter before reserving
        # its slot. Let only the queue head try to acquire a slot.
        if state.queue is None:
            state.queue = asyncio.Lock()
        state.waiting += 1
        try:
            async with asyncio.timeout(self._queue_timeout), state.queue:
                try:
                    state.limiter.acquire_on_behalf_of_nowait(token)
                except self._would_block:
                    await state.limiter.acquire_on_behalf_of(token)
        except TimeoutError as exc:
            raise ConcurrencyLimitError("Timed out waiting for a concurrency slot") from exc
        finally:
            state.waiting -= 1
            if state.waiting == 0:
                # A contended lock holds a reference to the loop it waited on.
                state.queue = None

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self.operations, call):
            async for event in call.stream():
                yield event
            return

        loop = asyncio.get_running_loop()
        with self._states_lock:
            state = self._states.get(loop)
            if state is None:
                state = self._states[loop] = _LoopState(self._new_limiter(self._max_concurrency))

        token = object()  # A stream can be closed in a different task than the one that opened it.
        await self._acquire(state, token)
        state.in_flight += 1
        try:
            async for event in call.stream():
                yield event
        finally:
            state.in_flight -= 1
            state.limiter.release_on_behalf_of(token)

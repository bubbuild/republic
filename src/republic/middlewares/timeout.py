"""Timeout budgets for provider calls and streaming output."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Collection
from contextlib import aclosing
from sys import float_info
from time import monotonic

from republic.errors import APITimeoutError
from republic.events import CallEvent, Retry
from republic.middlewares._common import applies_to, is_output_event, normalize_operations
from republic.providers import Call

__all__ = ["TimeoutMiddleware"]


class TimeoutMiddleware:
    """Limit total call time, time to first stream output, or idle time between outputs."""

    def __init__(
        self,
        *,
        total: float | None = None,
        first_output: float | None = None,
        idle: float | None = None,
        first_output_predicate: Callable[[CallEvent], bool] | None = None,
        operations: Collection[str] | None = None,
    ) -> None:
        self.operations = normalize_operations(operations)
        for name, limit in (("total", total), ("first_output", first_output), ("idle", idle)):
            if limit is not None and (
                isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 < limit <= float_info.max
            ):
                raise ValueError(f"{name} must be a finite positive number")
        if total is None and first_output is None and idle is None:
            raise ValueError("At least one of total, first_output, or idle must be set")
        self.total = total
        self.first_output = first_output
        self.idle = idle
        self.first_output_predicate = is_output_event if first_output_predicate is None else first_output_predicate

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        async with aclosing(call.stream()) as events:
            if not applies_to(self.operations, call):
                async for event in events:
                    yield event
                return

            first_output = self.first_output if call.operation == "stream" else None
            idle = self.idle if call.operation == "stream" else None
            idle_remaining: float | None = None
            committed = False
            started = monotonic()
            while True:
                pull_started = monotonic()
                budget = _next_budget(started, pull_started, self.total, first_output, idle, idle_remaining)
                try:
                    event = await _pull(call, events, budget, after_response=committed)
                except StopAsyncIteration:
                    return

                # Only time spent pulling downstream consumes the idle budget.
                if idle_remaining is not None:
                    idle_remaining -= monotonic() - pull_started
                if not isinstance(event, Retry):
                    committed = True
                if (first_output is not None or idle is not None) and self.first_output_predicate(event):
                    first_output = None
                    idle_remaining = idle
                yield event


def _next_budget(
    started: float,
    pull_started: float,
    total: float | None,
    first_output: float | None,
    idle: float | None,
    idle_remaining: float | None,
) -> tuple[float, str, float] | None:
    budgets: list[tuple[float, str, float]] = []
    if total is not None:
        budgets.append((started + total - pull_started, "total", total))
    if first_output is not None:
        budgets.append((started + first_output - pull_started, "first_output", first_output))
    if idle is not None and idle_remaining is not None:
        budgets.append((idle_remaining, "idle", idle))
    return min(budgets, key=lambda budget: budget[0], default=None)


async def _pull(
    call: Call,
    events: AsyncGenerator[CallEvent, None],
    budget: tuple[float, str, float] | None,
    *,
    after_response: bool = False,
) -> CallEvent:
    if budget is None:
        return await anext(events)
    remaining, phase, limit = budget
    message = f"{phase} timeout for provider {call.provider!r}, operation {call.operation!r} (limit: {limit} seconds)"
    if remaining <= 0:
        raise APITimeoutError(message, after_response=after_response)
    timeout = asyncio.timeout(remaining)
    try:
        async with timeout:
            event = await anext(events)
    except (TimeoutError, StopAsyncIteration) as exc:
        if not timeout.expired():
            raise
        raise APITimeoutError(message, after_response=after_response) from exc
    if timeout.expired():
        # A downstream layer may have suppressed the timeout's cancellation.
        raise APITimeoutError(message, after_response=after_response)
    return event

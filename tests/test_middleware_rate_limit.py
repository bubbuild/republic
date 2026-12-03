from __future__ import annotations

import asyncio
import importlib
import math
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from email.utils import formatdate
from typing import Any

import pytest

from republic.errors import APIStatusError, APITimeoutError
from republic.events import CallEvent, Completed, Retry, TextDelta
from republic.middlewares import RateLimitError
from republic.middlewares.rate_limit import RateLimitMiddleware
from republic.providers import Call


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
async def loop_clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(asyncio.get_running_loop(), "time", clock)
    return clock


def call(
    *events: CallEvent,
    operation: str = "chat",
    error: BaseException | None = None,
    on_start: Callable[[], None] | None = None,
) -> Call:
    async def source() -> AsyncGenerator[CallEvent, None]:
        if on_start is not None:
            on_start()
        for event in events:
            yield event
        if error is not None:
            raise error

    return Call("test", operation, "model", lambda: source())


async def collect(middleware: RateLimitMiddleware, request: Call) -> list[CallEvent]:
    return [event async for event in middleware(request)]


def unexpected_start() -> None:
    pytest.fail("Rejected call started pulling events")


async def reject_immediately(middleware: RateLimitMiddleware) -> RateLimitError:
    with pytest.raises(RateLimitError) as caught:
        async with asyncio.timeout(0):
            await collect(middleware, call(on_start=unexpected_start))
    return caught.value


async def run_ready_tasks() -> None:
    # A timer first wakes the limiter's future, which then wakes the call's task.
    for _ in range(3):
        await asyncio.sleep(0)


@pytest.mark.parametrize("field", ["max_rate", "time_period", "max_wait", "default_cooldown", "max_cooldown"])
@pytest.mark.parametrize("value", [True, False, -1, math.nan, math.inf, -math.inf])
def test_rejects_invalid_limits(field: str, value: float) -> None:
    kwargs: dict[str, Any] = {"max_rate": 1, field: value}
    with pytest.raises(ValueError, match=field):
        RateLimitMiddleware(**kwargs)


@pytest.mark.parametrize("field", ["max_rate", "time_period", "max_wait"])
def test_requires_positive_limits(field: str) -> None:
    kwargs: dict[str, Any] = {"max_rate": 1, field: 0}
    with pytest.raises(ValueError, match=field):
        RateLimitMiddleware(**kwargs)


def test_can_construct_before_event_loop() -> None:
    middleware = RateLimitMiddleware(1, default_cooldown=0, max_cooldown=0)
    event = Completed("ok")
    assert asyncio.run(collect(middleware, call(event))) == [event]


@pytest.mark.parametrize(("max_rate", "burst", "interval"), [(2, 2, 5), (0.25, 1, 40)])
async def test_limiter_paces_calls_after_initial_burst(
    loop_clock: Clock, max_rate: float, burst: int, interval: float
) -> None:
    middleware = RateLimitMiddleware(max_rate, time_period=10)
    event = Completed("ok")
    for _ in range(burst):
        assert await collect(middleware, call(event)) == [event]

    task = asyncio.create_task(collect(middleware, call(event)))
    try:
        await run_ready_tasks()
        assert not task.done()
        loop_clock.advance(interval - 1)
        await run_ready_tasks()
        assert not task.done()
        loop_clock.advance(1)
        await run_ready_tasks()
        assert task.done()
        assert task.result() == [event]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_nonwaiting_limiter_rejects_without_starting_call(loop_clock: Clock) -> None:
    middleware = RateLimitMiddleware(1, time_period=8, wait=False)
    await collect(middleware, call())
    assert (await reject_immediately(middleware)).retry_after == 8

    loop_clock.advance(8)
    assert await collect(middleware, call()) == []


async def test_limiter_wait_budget_covers_cooldown_and_capacity(loop_clock: Clock) -> None:
    middleware = RateLimitMiddleware(1, time_period=10, max_wait=3, clock=loop_clock)
    retry = Retry(APIStatusError(429, "slow down"), attempt=1, delay=2)
    assert await collect(middleware, call(retry)) == [retry]
    task = asyncio.create_task(collect(middleware, call(on_start=unexpected_start)))
    try:
        await run_ready_tasks()
        assert not task.done()
        loop_clock.advance(2)
        await run_ready_tasks()
        assert not task.done()
        loop_clock.advance(1)
        await run_ready_tasks()
        assert task.done()
        with pytest.raises(RateLimitError, match="Timed out"):
            task.result()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(("wait", "max_wait"), [(False, None), (True, 1)])
async def test_retry_cooldown_rejects_sibling_before_provider_runs(
    loop_clock: Clock, wait: bool, max_wait: float | None
) -> None:
    middleware = RateLimitMiddleware(5, wait=wait, max_wait=max_wait, clock=loop_clock)
    retry = Retry(APIStatusError(429, "slow down", headers={"Retry-After": "5"}), attempt=1, delay=10)
    delta = TextDelta("ok")
    async with aclosing(middleware(call(retry, delta))) as events:
        assert await anext(events) is retry
        assert middleware.cooldown_remaining == 5
        assert (await reject_immediately(middleware)).retry_after == 5
        assert await anext(events) is delta

    loop_clock.advance(5)
    assert middleware.cooldown_remaining == 0
    assert await collect(middleware, call(delta)) == [delta]


async def test_waiting_sibling_observes_extended_cooldown(loop_clock: Clock) -> None:
    middleware = RateLimitMiddleware(5, clock=loop_clock)
    first = Retry(APIStatusError(429, "slow down"), attempt=1, delay=2)
    extension = Retry(APIStatusError(429, "still limited"), attempt=2, delay=4)
    shorter = Retry(APIStatusError(429, "still limited"), attempt=3, delay=1)
    event = Completed("ok")
    async with aclosing(middleware(call(first, extension, shorter))) as source:
        assert await anext(source) is first
        task = asyncio.create_task(collect(middleware, call(event)))
        try:
            await run_ready_tasks()
            assert not task.done()
            loop_clock.advance(1)
            assert await anext(source) is extension
            assert await anext(source) is shorter
            assert middleware.cooldown_remaining == 4

            loop_clock.advance(1)  # Original cooldown expires, but the extension is active.
            await run_ready_tasks()
            assert not task.done()
            loop_clock.advance(3)
            await run_ready_tasks()
            assert task.done()
            assert task.result() == [event]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_cooldown_rechecked_after_capacity_wait(loop_clock: Clock) -> None:
    middleware = RateLimitMiddleware(1, time_period=1, max_wait=3, default_cooldown=5, clock=loop_clock)
    error = APIStatusError(429, "slow down")
    event = TextDelta("partial")
    async with aclosing(middleware(call(event, error=error))) as source:
        assert await anext(source) is event
        task = asyncio.create_task(collect(middleware, call(on_start=unexpected_start)))
        try:
            await run_ready_tasks()
            assert not task.done()
            with pytest.raises(APIStatusError) as caught:
                await anext(source)
            assert caught.value is error
            loop_clock.advance(1)
            await run_ready_tasks()
            assert task.done()
            with pytest.raises(RateLimitError) as rejected:
                task.result()
            assert rejected.value.retry_after == 4
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    ("retry_after", "expected"),
    [
        (None, 3),
        ("invalid", 3),
        ("2", 2),
        ("0", 0),
        ("100", 8),
        (formatdate(1_700_000_004, usegmt=True), 4),
        (formatdate(1_700_000_030, usegmt=True), 8),
    ],
)
async def test_terminal_429_cooldown(monkeypatch: pytest.MonkeyPatch, retry_after: str | None, expected: float) -> None:
    monkeypatch.setattr("time.time", lambda: 1_700_000_000.0)
    middleware = RateLimitMiddleware(5, wait=False, default_cooldown=3, max_cooldown=8, clock=Clock())
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    error = APIStatusError(429, "slow down", headers=headers)
    with pytest.raises(APIStatusError) as caught:
        await collect(middleware, call(error=error))
    assert caught.value is error
    assert middleware.cooldown_remaining == expected
    if expected:
        assert (await reject_immediately(middleware)).retry_after == expected
    else:
        assert await collect(middleware, call()) == []


@pytest.mark.parametrize(("delay", "expected"), [(0, 3), (-1, 3), (2, 2), (100, 8)])
async def test_retry_cooldown_falls_back_to_event_delay_or_default(delay: float, expected: float) -> None:
    middleware = RateLimitMiddleware(5, default_cooldown=3, max_cooldown=8, clock=Clock())
    retry = Retry(APIStatusError(429, "slow down", headers={"Retry-After": "invalid"}), attempt=1, delay=delay)
    [event] = await collect(middleware, call(retry))
    assert event is retry
    assert middleware.cooldown_remaining == expected


@pytest.mark.parametrize(
    ("error", "observe_cooldown"),
    [
        (APIStatusError(429, "slow down"), False),
        (APIStatusError(503, "unavailable"), True),
        (APIStatusError(401, "not authorized"), True),
        (APITimeoutError("timed out"), True),
    ],
)
async def test_unobserved_errors_and_retry_events_pass_through(error: Exception, observe_cooldown: bool) -> None:
    middleware = RateLimitMiddleware(5, wait=False, cooldown_on_429=observe_cooldown, clock=Clock())
    retry = Retry(error, attempt=1, delay=5)
    async with aclosing(middleware(call(retry, error=error))) as events:
        assert await anext(events) is retry
        assert middleware.cooldown_remaining == 0
        with pytest.raises(type(error)) as caught:
            await anext(events)
    assert caught.value is error
    assert middleware.cooldown_remaining == 0
    assert await collect(middleware, call()) == []


@pytest.mark.parametrize("error", [asyncio.CancelledError(), GeneratorExit()])
async def test_control_flow_exceptions_pass_through(error: BaseException) -> None:
    middleware = RateLimitMiddleware(5, clock=Clock())
    with pytest.raises(type(error)) as caught:
        await collect(middleware, call(error=error))
    assert caught.value is error
    assert middleware.cooldown_remaining == 0


async def test_operation_filter_bypasses_capacity_and_cooldown() -> None:
    middleware = RateLimitMiddleware(1, wait=False, operations={"chat"}, clock=Clock())
    retry = Retry(APIStatusError(429, "slow down"), attempt=1, delay=5)
    event = Completed("ok")
    assert await collect(middleware, call(retry, operation="embed")) == [retry]
    assert middleware.cooldown_remaining == 0
    assert await collect(middleware, call(retry)) == [retry]
    assert middleware.cooldown_remaining == 5
    assert await collect(middleware, call(event, operation="embed")) == [event]
    assert (await reject_immediately(middleware)).retry_after == 5


def test_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    import_module = importlib.import_module

    def missing(name: str, package: str | None = None) -> Any:
        if name == "aiolimiter":
            raise ModuleNotFoundError(name)
        return import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ImportError, match=r"RateLimitMiddleware.*republic\[rate-limit\]"):
        RateLimitMiddleware(1)

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

import httpx2
import pytest

import republic
from republic.errors import APIStatusError, APITimeoutError
from republic.events import CallEvent, Completed, ReasoningDelta, Retry, TextDelta, UsageDelta
from republic.middlewares import timeout
from republic.middlewares.timeout import TimeoutMiddleware
from republic.providers import Call
from tests.test_middleware import Recording, reply


@dataclass
class Clock:
    now: float = 100.0


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(timeout, "monotonic", lambda: clock.now)
    return clock


def make_call(events: AsyncGenerator[CallEvent, None], operation: str = "stream") -> Call:
    return Call("openai", operation, None if operation == "list_models" else "test", lambda: events)


@pytest.mark.parametrize("phase", ["total", "first_output", "idle"])
@pytest.mark.parametrize("limit", [True, False, 0, -1, float("nan"), float("inf"), -float("inf"), "1"])
def test_invalid_timeout_limit(phase: str, limit: Any) -> None:
    with pytest.raises(ValueError, match=phase):
        TimeoutMiddleware(**{phase: limit})


def test_at_least_one_timeout_is_required() -> None:
    with pytest.raises(ValueError, match="At least one"):
        TimeoutMiddleware()


@pytest.mark.parametrize("operation", ["chat", "stream"])
async def test_total_timeout_closes_a_stalled_call(operation: str) -> None:
    closed = False

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        nonlocal closed
        try:
            await asyncio.sleep(0.2)
            yield Completed("too late")
        finally:
            closed = True

    middleware = TimeoutMiddleware(total=0.01, operations=[operation])
    async with aclosing(middleware(make_call(downstream(), operation))) as events:
        with pytest.raises(APITimeoutError, match=rf"total.*openai.*{operation}.*0\.01"):
            await anext(events)
        assert closed


@pytest.mark.parametrize("yield_after_cancellation", [False, True])
async def test_timeout_closes_downstream_even_if_it_suppresses_cancellation(yield_after_cancellation: bool) -> None:
    closed = False

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        nonlocal closed
        try:
            await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            if yield_after_cancellation:
                yield Completed("too late")
        finally:
            closed = True

    middleware = TimeoutMiddleware(total=0.01)
    async with aclosing(middleware(make_call(downstream()))) as events:
        with pytest.raises(APITimeoutError, match="total"):
            await anext(events)
        assert closed


async def test_total_deadline_spans_pulls_and_consumer_time(clock: Clock) -> None:
    first = TextDelta("first")
    closed = False

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        nonlocal closed
        try:
            clock.now += 7
            yield first
            pytest.fail("The expired deadline must prevent another pull")
        finally:
            closed = True

    async with aclosing(TimeoutMiddleware(total=10)(make_call(downstream()))) as events:
        assert await anext(events) is first
        clock.now += 3
        with pytest.raises(APITimeoutError, match="total"):
            await anext(events)
        assert closed


async def test_total_timeout_during_provider_retry_backoff() -> None:
    recording = Recording()
    responses = [httpx2.Response(503, headers={"Retry-After": "5"}), reply()]
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: responses.pop(0))) as client:
        model = republic.get_model(
            "openai:test",
            api_format="chat",
            http_client=client,
            max_retries=1,
            middlewares=[recording, TimeoutMiddleware(total=0.1)],
        )
        with pytest.raises(APITimeoutError, match=r"total.*openai.*chat"):
            await model.chat("Hi")
    [retry] = recording.retries
    assert (retry.attempt, retry.delay) == (1, 5)
    assert len(responses) == 1


async def test_first_output_timeout_yields_retries_and_usage_without_resetting(clock: Clock) -> None:
    retry = Retry(APIStatusError(503, "unavailable"), attempt=1, delay=4)
    usage = UsageDelta(republic.TokenUsage(input_tokens=1))

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        clock.now += 4
        yield retry
        clock.now += 4
        yield usage
        await asyncio.sleep(0.1)
        yield TextDelta("too late")

    async with aclosing(TimeoutMiddleware(first_output=10)(make_call(downstream()))) as events:
        assert await anext(events) is retry
        assert await anext(events) is usage
        clock.now += 2
        with pytest.raises(APITimeoutError, match=r"first_output.*openai.*stream.*10"):
            await anext(events)


@pytest.mark.parametrize(("total", "first_output", "phase"), [(0.01, 1, "total"), (1, 0.01, "first_output")])
async def test_earliest_deadline_limits_a_pull(total: float, first_output: float, phase: str) -> None:
    async def downstream() -> AsyncGenerator[CallEvent, None]:
        await asyncio.sleep(0.1)
        yield TextDelta("too late")

    middleware = TimeoutMiddleware(total=total, first_output=first_output)
    async with aclosing(middleware(make_call(downstream()))) as events:
        with pytest.raises(APITimeoutError, match=phase):
            await anext(events)


async def test_first_output_disables_the_deadline_after_output(clock: Clock) -> None:
    async def downstream() -> AsyncGenerator[CallEvent, None]:
        clock.now += 4
        yield ReasoningDelta("thinking")
        yield Completed("done")

    middleware = TimeoutMiddleware(first_output=5)
    async with aclosing(middleware(make_call(downstream()))) as events:
        assert await anext(events) == ReasoningDelta("thinking")
        clock.now += 10
        assert [event async for event in events] == [Completed("done")]


@pytest.mark.parametrize("text_in_time", [False, True])
async def test_custom_first_output_predicate(clock: Clock, text_in_time: bool) -> None:
    async def downstream() -> AsyncGenerator[CallEvent, None]:
        yield ReasoningDelta("thinking")
        yield TextDelta("visible")
        yield Completed("done")

    middleware = TimeoutMiddleware(first_output=5, first_output_predicate=lambda event: isinstance(event, TextDelta))
    async with aclosing(middleware(make_call(downstream()))) as events:
        assert await anext(events) == ReasoningDelta("thinking")
        clock.now += 4 if text_in_time else 5
        if not text_in_time:
            with pytest.raises(APITimeoutError, match="first_output"):
                await anext(events)
            return
        assert await anext(events) == TextDelta("visible")
        clock.now += 10
        assert [event async for event in events] == [Completed("done")]


async def test_idle_timeout_starts_with_first_qualifying_output(clock: Clock) -> None:
    usage = UsageDelta(republic.TokenUsage(input_tokens=1))

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        clock.now += 1
        yield usage
        clock.now += 1
        yield TextDelta("first")
        await asyncio.sleep(0.2)
        yield TextDelta("too late")

    async with aclosing(TimeoutMiddleware(idle=0.01)(make_call(downstream()))) as events:
        assert await anext(events) is usage
        assert await anext(events) == TextDelta("first")
        with pytest.raises(APITimeoutError, match=r"idle.*openai.*stream.*0\.01"):
            await anext(events)


@pytest.mark.parametrize("output_resets_idle", [False, True])
async def test_idle_budget_accumulates_across_usage_heartbeats(clock: Clock, output_resets_idle: bool) -> None:
    usage = UsageDelta(republic.TokenUsage(output_tokens=1))
    second = TextDelta("second") if output_resets_idle else usage

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        yield TextDelta("first")
        clock.now += 0.49
        yield usage
        clock.now += 0.49
        yield second
        await asyncio.sleep(0.1)
        yield Completed("done")

    middleware = TimeoutMiddleware(idle=1)
    async with aclosing(middleware(make_call(downstream()))) as events:
        assert await anext(events) == TextDelta("first")
        assert await anext(events) is usage
        assert await anext(events) is second
        if output_resets_idle:
            assert [event async for event in events] == [Completed("done")]
        else:
            with pytest.raises(APITimeoutError, match="idle"):
                await anext(events)


async def test_consumer_can_pause_longer_than_idle_after_any_event() -> None:
    usage = UsageDelta(republic.TokenUsage(output_tokens=1))

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        yield TextDelta("first")
        yield usage
        yield TextDelta("second")
        yield Completed("done")

    async with aclosing(TimeoutMiddleware(idle=0.01)(make_call(downstream()))) as events:
        assert await anext(events) == TextDelta("first")
        await asyncio.sleep(0.03)
        assert await anext(events) is usage
        await asyncio.sleep(0.03)
        assert [event async for event in events] == [TextDelta("second"), Completed("done")]


@pytest.mark.parametrize("operation", ["chat", "embed", "list_models"])
async def test_non_stream_calls_ignore_stream_timeouts(clock: Clock, operation: str) -> None:
    def unexpected_predicate(event: CallEvent) -> bool:
        pytest.fail("Non-stream calls must not evaluate the output predicate")

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        clock.now += 10
        yield Completed("done")
        clock.now += 10

    middleware = TimeoutMiddleware(first_output=1, idle=1, first_output_predicate=unexpected_predicate)
    assert [event async for event in middleware(make_call(downstream(), operation))] == [Completed("done")]


@pytest.mark.parametrize("operations", [(), ("stream",)])
async def test_operations_filter_bypasses_timeout(clock: Clock, operations: tuple[str, ...]) -> None:
    async def downstream() -> AsyncGenerator[CallEvent, None]:
        clock.now += 10
        yield Completed("done")

    middleware = TimeoutMiddleware(total=1, operations=operations)
    assert [event async for event in middleware(make_call(downstream(), "chat"))] == [Completed("done")]


@pytest.mark.parametrize("operations", [None, ("chat",)])
async def test_early_consumer_break_closes_downstream(operations: tuple[str, ...] | None) -> None:
    closed = False

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        nonlocal closed
        try:
            yield TextDelta("first")
            pytest.fail("The consumer ended the iteration")
        except GeneratorExit:
            closed = True
            raise

    middleware = TimeoutMiddleware(total=1, operations=operations)
    async with aclosing(middleware(make_call(downstream()))) as events:
        async for event in events:
            assert event == TextDelta("first")
            break
    assert closed


@pytest.mark.parametrize(
    "error", [APIStatusError(400, "bad request"), TimeoutError("downstream"), APITimeoutError("transport")]
)
async def test_downstream_exceptions_pass_through_unchanged(error: Exception) -> None:
    async def downstream() -> AsyncGenerator[CallEvent, None]:
        yield TextDelta("first")
        raise error

    async with aclosing(TimeoutMiddleware(total=1)(make_call(downstream()))) as events:
        assert await anext(events) == TextDelta("first")
        with pytest.raises(type(error)) as caught:
            await anext(events)
        assert caught.value is error


async def test_external_cancellation_passes_through_unchanged() -> None:
    started = asyncio.Event()
    cancellations = []

    async def downstream() -> AsyncGenerator[CallEvent, None]:
        started.set()
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError as exc:
            cancellations.append(exc)
            raise
        yield Completed("done")

    async def consume() -> None:
        async for _ in TimeoutMiddleware(total=10)(make_call(downstream())):
            pytest.fail("The pull should have been cancelled")

    task = asyncio.create_task(consume())
    await started.wait()
    task.cancel("consumer cancelled")
    with pytest.raises(asyncio.CancelledError, match="consumer cancelled") as caught:
        await task
    assert cancellations == [caught.value]


async def test_per_attempt_timeout_inside_retry_retries_before_output_only() -> None:
    attempts = 0

    async def source() -> AsyncGenerator[CallEvent, None]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.sleep(0.2)
            yield TextDelta("too late")
        yield TextDelta("first")
        await asyncio.sleep(0.2)
        yield Completed("too late")

    retry = republic.middlewares.RetryMiddleware(max_retries=2, retry_delay=0)
    per_attempt_timeout = TimeoutMiddleware(first_output=0.01, idle=0.01)

    def attempt() -> AsyncGenerator[CallEvent, None]:
        return per_attempt_timeout(Call("openai", "stream", "test", source))

    seen: list[CallEvent] = []
    with pytest.raises(APITimeoutError, match="idle") as caught:
        async for event in retry(Call("openai", "stream", "test", attempt)):
            seen.append(event)

    assert attempts == 2
    assert len(seen) == 2
    assert isinstance(seen[0], Retry)
    assert seen[1] == TextDelta("first")
    assert not republic.middlewares.default_retry_predicate(caught.value)

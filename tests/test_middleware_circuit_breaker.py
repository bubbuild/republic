from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

import httpx2
import pytest

import republic
from republic.errors import APIConnectionError, APIResponseError, APIStatusError, APITimeoutError
from republic.events import CallEvent, Completed, Retry, TextDelta
from republic.middlewares import CircuitBreakerOpenError, MiddlewareError
from republic.middlewares.circuit_breaker import CircuitBreakerMiddleware, CircuitState
from republic.providers import Call


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_call(*items: CallEvent | BaseException, operation: str = "chat") -> Call:
    async def events() -> AsyncGenerator[CallEvent, None]:
        for item in items:
            if isinstance(item, BaseException):
                raise item
            yield item

    return Call("test", operation, "test-model", lambda: events())


async def collect(
    breaker: CircuitBreakerMiddleware, *items: CallEvent | BaseException, operation: str = "chat"
) -> list[CallEvent]:
    return [event async for event in breaker(make_call(*items, operation=operation))]


async def fail(breaker: CircuitBreakerMiddleware, error: BaseException) -> None:
    with pytest.raises(type(error)) as caught:
        await collect(breaker, error)
    assert caught.value is error


async def trip(breaker: CircuitBreakerMiddleware) -> None:
    await fail(breaker, APIStatusError(503, "unavailable"))
    assert breaker.state is CircuitState.OPEN


@pytest.mark.parametrize("name", ["failure_threshold", "success_threshold", "half_open_max_calls"])
@pytest.mark.parametrize("value", [0, -1, True, False, 1.0, 1.5, "1", None])
def test_invalid_thresholds(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name):
        CircuitBreakerMiddleware(**{name: value})


@pytest.mark.parametrize("value", [0, -1, True, False, float("inf"), -float("inf"), float("nan"), "1", None])
def test_invalid_recovery_timeout(value: Any) -> None:
    with pytest.raises(ValueError, match="recovery_timeout"):
        CircuitBreakerMiddleware(recovery_timeout=value)


def test_bare_string_operations_is_rejected() -> None:
    with pytest.raises(TypeError, match="operations"):
        CircuitBreakerMiddleware(operations="chat")


async def test_consecutive_terminal_failures_trip_the_breaker() -> None:
    breaker = CircuitBreakerMiddleware(failure_threshold=3, clock=FakeClock())
    errors = [APIStatusError(500, "server error"), APIConnectionError("disconnected"), APITimeoutError("timed out")]
    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_count == breaker.retry_after == 0
    for count, error in enumerate(errors, start=1):
        await fail(breaker, error)
        assert breaker.failure_count == count
        assert breaker.state is (CircuitState.CLOSED if count < 3 else CircuitState.OPEN)
    assert breaker.retry_after == 30.0


async def test_success_requires_completed_event_and_clean_exhaustion() -> None:
    breaker = CircuitBreakerMiddleware(failure_threshold=3)
    await fail(breaker, APIConnectionError("disconnected"))
    partial = TextDelta("partial output")
    assert await collect(breaker, partial) == [partial]
    assert breaker.failure_count == 1

    result = Completed("result")
    error = APIStatusError(503, "late error")
    with pytest.raises(APIStatusError) as caught:
        await collect(breaker, result, error)
    assert caught.value is error
    assert breaker.failure_count == 2

    assert await collect(breaker, result) == [result]
    assert breaker.failure_count == 0
    assert breaker.state is CircuitState.CLOSED


@pytest.mark.parametrize(
    "error",
    [
        *(APIStatusError(status, "client error") for status in (400, 401, 403, 404, 422, 429)),
        MiddlewareError("rejected locally"),
        APIResponseError("invalid provider response"),
        ValueError("invalid argument"),
        asyncio.CancelledError(),
    ],
)
@pytest.mark.parametrize("half_open", [False, True])
async def test_neutral_errors_do_not_count_and_release_probe(error: BaseException, half_open: bool) -> None:
    clock = FakeClock()
    breaker = CircuitBreakerMiddleware(failure_threshold=2, recovery_timeout=10, clock=clock)
    await fail(breaker, APIConnectionError("disconnected"))
    if half_open:
        await trip(breaker)
        clock.advance(10)
    expected_state = CircuitState.HALF_OPEN if half_open else CircuitState.CLOSED
    assert breaker.state is expected_state

    await fail(breaker, error)
    assert breaker.state is expected_state
    assert breaker.failure_count == (2 if half_open else 1)

    await collect(breaker, Completed("healthy"))
    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_count == 0


async def test_retry_events_pass_through_without_counting_as_failures() -> None:
    breaker = CircuitBreakerMiddleware(failure_threshold=2)
    await fail(breaker, APIConnectionError("disconnected"))
    retry = Retry(APIStatusError(503, "retried"), attempt=1, delay=0.0)
    result = Completed("result")
    async with aclosing(breaker(make_call(retry, result))) as events:
        assert await anext(events) is retry
        assert breaker.failure_count == 1
        assert breaker.state is CircuitState.CLOSED
        assert await anext(events) is result
        assert breaker.failure_count == 1
        assert [event async for event in events] == []
    assert breaker.failure_count == 0
    assert breaker.state is CircuitState.CLOSED


async def test_open_rejects_before_sending_http_request() -> None:
    clock = FakeClock()
    breaker = CircuitBreakerMiddleware(failure_threshold=1, recovery_timeout=10, clock=clock)
    requests: list[httpx2.Request] = []

    def send(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(503)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client:
        model = republic.get_model(
            "openai:test", api_format="chat", http_client=client, max_retries=0, middlewares=[breaker]
        )
        with pytest.raises(APIStatusError):
            await model.chat("First call")
        clock.advance(2.5)
        with pytest.raises(CircuitBreakerOpenError, match="is open") as caught:
            await model.chat("Blocked call")
        assert caught.value.retry_after == breaker.retry_after == 7.5
        assert breaker.state is CircuitState.OPEN
        assert len(requests) == 1


@pytest.mark.parametrize("success_threshold", [1, 3])
async def test_half_open_limits_concurrent_probes_and_closes_on_enough_successes(success_threshold: int) -> None:
    clock = FakeClock()
    breaker = CircuitBreakerMiddleware(
        failure_threshold=1,
        recovery_timeout=10,
        success_threshold=success_threshold,
        half_open_max_calls=2,
        clock=clock,
    )
    await trip(breaker)
    clock.advance(10)
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.retry_after == 0.0

    first_result, second_result = Completed("first"), Completed("second")
    entered = False

    async def excess_events() -> AsyncGenerator[CallEvent, None]:
        nonlocal entered
        entered = True
        yield Completed("excess")

    async with (
        aclosing(breaker(make_call(first_result))) as first,
        aclosing(breaker(make_call(second_result))) as second,
    ):
        assert await anext(first) is first_result
        assert await anext(second) is second_result
        with pytest.raises(CircuitBreakerOpenError, match="probe capacity is full") as caught:
            await anext(breaker(Call("test", "chat", "test-model", lambda: excess_events())))
        assert not entered
        assert caught.value.retry_after is None

        assert [event async for event in first] == []
        if success_threshold == 1:
            assert breaker.state is CircuitState.CLOSED
        else:
            assert breaker.state is CircuitState.HALF_OPEN
            # The finished probe freed a slot while the second probe is still active.
            await collect(breaker, Completed("replacement"))
            assert breaker.state is CircuitState.HALF_OPEN
        assert [event async for event in second] == []
    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_count == 0
    assert breaker.retry_after == 0.0


async def test_failed_probe_immediately_reopens_and_restarts_cooldown() -> None:
    clock = FakeClock()
    breaker = CircuitBreakerMiddleware(failure_threshold=2, recovery_timeout=10, success_threshold=2, clock=clock)
    await fail(breaker, APIConnectionError("disconnected"))
    await trip(breaker)
    clock.advance(10)
    await collect(breaker, Completed("first probe"))  # Admission notices the expired cooldown.
    assert breaker.state is CircuitState.HALF_OPEN
    clock.advance(4)

    await fail(breaker, APITimeoutError("probe timed out"))
    assert breaker.state is CircuitState.OPEN
    assert breaker.retry_after == 10
    clock.advance(10)
    await collect(breaker, Completed("fresh probe"))
    assert breaker.state is CircuitState.HALF_OPEN  # The previous success was discarded.
    await collect(breaker, Completed("second fresh probe"))
    assert breaker.state is CircuitState.CLOSED


@pytest.mark.parametrize("event", [TextDelta("partial output"), Completed("not yet exhausted")])
@pytest.mark.parametrize("half_open", [False, True])
async def test_early_close_is_neutral_and_releases_probe(event: CallEvent, half_open: bool) -> None:
    clock = FakeClock()
    classified: list[BaseException] = []

    def count_everything(error: BaseException) -> bool:
        classified.append(error)
        return True

    breaker = CircuitBreakerMiddleware(
        failure_threshold=2, recovery_timeout=10, failure_predicate=count_everything, clock=clock
    )
    await fail(breaker, APIConnectionError("disconnected"))
    if half_open:
        await trip(breaker)
        clock.advance(10)
    classified.clear()
    async with aclosing(breaker(make_call(event))) as stream:
        assert await anext(stream) is event
    assert classified == []
    assert breaker.state is (CircuitState.HALF_OPEN if half_open else CircuitState.CLOSED)
    assert breaker.failure_count == (2 if half_open else 1)

    await collect(breaker, Completed("healthy"))
    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_count == 0


async def test_cancelling_an_active_probe_releases_the_slot() -> None:
    clock = FakeClock()
    breaker = CircuitBreakerMiddleware(
        failure_threshold=1, recovery_timeout=10, failure_predicate=lambda error: True, clock=clock
    )
    await trip(breaker)
    clock.advance(10)
    waiting = asyncio.Event()

    async def blocked_events() -> AsyncGenerator[CallEvent, None]:
        waiting.set()
        await asyncio.Future[None]()
        yield Completed("unreachable")

    async with aclosing(breaker(Call("test", "stream", "test-model", lambda: blocked_events()))) as probe:
        task = asyncio.create_task(anext(probe))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert breaker.state is CircuitState.HALF_OPEN
    await collect(breaker, Completed("healthy"))
    assert breaker.state is CircuitState.CLOSED


async def test_probe_without_completed_event_is_neutral() -> None:
    clock = FakeClock()
    breaker = CircuitBreakerMiddleware(failure_threshold=1, recovery_timeout=10, clock=clock)
    await trip(breaker)
    clock.advance(10)
    await collect(breaker, TextDelta("incomplete"))
    assert breaker.state is CircuitState.HALF_OPEN
    await collect(breaker, Completed("healthy"))
    assert breaker.state is CircuitState.CLOSED


@pytest.mark.parametrize("stale_fails", [False, True])
async def test_stale_probe_cannot_change_new_half_open_generation(stale_fails: bool) -> None:
    clock = FakeClock()
    breaker = CircuitBreakerMiddleware(failure_threshold=1, recovery_timeout=10, half_open_max_calls=2, clock=clock)
    await trip(breaker)
    clock.advance(10)
    partial = TextDelta("stale probe")
    error = APIConnectionError("stale failure")
    tail = error if stale_fails else Completed("stale success")

    async with aclosing(breaker(make_call(partial, tail))) as stale:
        assert await anext(stale) is partial
        await trip(breaker)  # The second probe fails while the first is still active.
        clock.advance(10)
        result = Completed("current success")
        async with (
            aclosing(breaker(make_call(result))) as first,
            aclosing(breaker(make_call(result))) as second,
        ):
            assert await anext(first) is result
            assert await anext(second) is result
            if stale_fails:
                with pytest.raises(APIConnectionError) as caught:
                    await anext(stale)
                assert caught.value is error
            else:
                assert [event async for event in stale] == [tail]

            assert breaker.state is CircuitState.HALF_OPEN
            with pytest.raises(CircuitBreakerOpenError, match="probe capacity is full"):
                await collect(breaker, Completed("excess"))
            assert [event async for event in first] == []
            assert breaker.state is CircuitState.CLOSED


async def test_custom_failure_predicate_and_state_change_notifications() -> None:
    clock = FakeClock()
    transitions: list[tuple[CircuitState, CircuitState]] = []

    def record(old: CircuitState, new: CircuitState) -> None:
        transitions.append((old, new))

    breaker = CircuitBreakerMiddleware(
        failure_threshold=1,
        recovery_timeout=10,
        failure_predicate=lambda error: isinstance(error, ValueError),
        on_state_change=record,
        clock=clock,
    )
    await fail(breaker, APIStatusError(503, "ignored by custom predicate"))
    assert breaker.state is CircuitState.CLOSED
    await fail(breaker, ValueError("counted by custom predicate"))
    clock.advance(10)
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.state is CircuitState.HALF_OPEN
    await collect(breaker, Completed("healthy"))
    assert transitions == [
        (CircuitState.CLOSED, CircuitState.OPEN),
        (CircuitState.OPEN, CircuitState.HALF_OPEN),
        (CircuitState.HALF_OPEN, CircuitState.CLOSED),
    ]


async def test_broken_state_change_callback_does_not_break_calls(caplog: pytest.LogCaptureFixture) -> None:
    clock = FakeClock()

    def broken_callback(old: CircuitState, new: CircuitState) -> None:
        raise RuntimeError(f"Cannot record {old} -> {new}")

    breaker = CircuitBreakerMiddleware(failure_threshold=1, on_state_change=broken_callback, clock=clock)
    await trip(breaker)
    clock.advance(30)
    result = Completed("healthy")
    assert await collect(breaker, result) == [result]
    assert breaker.state is CircuitState.CLOSED
    assert caplog.messages.count("Circuit breaker state change callback failed") == 3


async def test_broken_predicate_preserves_the_original_error(caplog: pytest.LogCaptureFixture) -> None:
    def broken_predicate(error: BaseException) -> bool:
        raise ValueError("cannot classify provider error")

    breaker = CircuitBreakerMiddleware(failure_threshold=1, failure_predicate=broken_predicate)
    await fail(breaker, APIConnectionError("disconnected"))
    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_count == 0
    assert "Circuit breaker failure predicate raised an exception" in caplog.messages


@pytest.mark.parametrize("reset_state", [CircuitState.CLOSED, CircuitState.OPEN, CircuitState.HALF_OPEN])
async def test_reset_clears_counts_and_invalidates_in_flight_outcomes(reset_state: CircuitState) -> None:
    clock = FakeClock()
    transitions: list[tuple[CircuitState, CircuitState]] = []
    breaker = CircuitBreakerMiddleware(
        failure_threshold=2,
        recovery_timeout=10,
        on_state_change=lambda old, new: transitions.append((old, new)),
        clock=clock,
    )
    await fail(breaker, APIConnectionError("first failure"))
    if reset_state is CircuitState.HALF_OPEN:
        await trip(breaker)
        clock.advance(10)

    result = Completed("in flight")
    async with aclosing(breaker(make_call(result))) as old_call:
        assert await anext(old_call) is result
        if reset_state is CircuitState.OPEN:
            await trip(breaker)
        assert breaker.state is reset_state
        transitions.clear()

        breaker.reset()
        assert breaker.state is CircuitState.CLOSED
        assert breaker.failure_count == breaker.retry_after == 0
        assert transitions == ([] if reset_state is CircuitState.CLOSED else [(reset_state, CircuitState.CLOSED)])
        await fail(breaker, APIConnectionError("first failure after reset"))
        assert [event async for event in old_call] == []
        assert breaker.failure_count == 1


async def test_operation_filter_bypasses_both_tracking_and_rejection() -> None:
    breaker = CircuitBreakerMiddleware(failure_threshold=1, operations={"stream"}, clock=FakeClock())
    error = APIConnectionError("disconnected")
    await fail(breaker, error)  # The default operation of the helper is chat.
    assert breaker.state is CircuitState.CLOSED
    with pytest.raises(APIConnectionError) as caught:
        await collect(breaker, error, operation="stream")
    assert caught.value is error
    assert breaker.state is CircuitState.OPEN

    result = Completed("result")
    [event] = await collect(breaker, result, operation="embed")
    assert event is result
    assert breaker.state is CircuitState.OPEN
    assert breaker.failure_count == 1
    with pytest.raises(CircuitBreakerOpenError):
        await collect(breaker, result, operation="stream")

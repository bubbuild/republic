"""Tests for native RetryMiddleware and Call.open() replacement semantics."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import httpx2
import pytest

import republic
from republic.errors import APIResponseError, APIStatusError, APITimeoutError
from republic.events import CallEvent, Completed, Retry, TextDelta
from republic.middlewares import ALL_MIDDLEWARES, RetryMiddleware, get_middleware
from republic.providers import Call
from tests.test_http_reliability import sse


def _reply(text: str = "ok", *, streaming: bool = False) -> httpx2.Response:
    if streaming:
        return sse([{"choices": [{"delta": {"content": text}}]}, "[DONE]"])
    return httpx2.Response(200, json={"choices": [{"message": {"content": text}}]})


def test_registry_exports_retry_middleware() -> None:
    assert RetryMiddleware in ALL_MIDDLEWARES
    assert get_middleware("retry") is RetryMiddleware
    with pytest.raises(ValueError, match="Allowed middlewares:"):
        get_middleware("unknown")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_retries": -1}, "max_retries"),
        ({"max_retries": True}, "max_retries"),
        ({"retry_delay": -0.1}, "Retry delays"),
        ({"retry_delay": float("nan")}, "Retry delays"),
        ({"max_retry_delay": float("inf")}, "Retry delays"),
        ({"max_retry_delay": False}, "Retry delays"),
    ],
)
def test_validation_rejects_invalid_arguments(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RetryMiddleware(**kwargs)


async def test_explicit_retry_middleware_replaces_default_without_doubling() -> None:
    attempts = 0

    def send(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(503, text="down")

    # Provider default max_retries=2 is replaced by explicit RetryMiddleware(max_retries=1)
    retry = RetryMiddleware(max_retries=1, retry_delay=0.0, max_retry_delay=0.0)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client:
        model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[retry])
        with pytest.raises(APIStatusError):
            await model.chat("Hi")

    # 1 initial + 1 retry = 2 total attempts (not 2 * 3 = 6)
    assert attempts == 2


def _observe_retries(target: list[Retry]):
    async def middleware(call: Call) -> AsyncGenerator[CallEvent, None]:
        async for event in call.events:
            if isinstance(event, Retry):
                target.append(event)
            yield event

    return middleware


async def test_custom_user_retry_middleware_can_replace_default_via_call_open() -> None:
    attempts = 0
    seen_retries: list[int] = []
    outer_retries: list[Retry] = []

    async def custom_retry(call: Call) -> AsyncGenerator[CallEvent, None]:
        events = call.events
        for attempt in range(1, 4):
            retry_exc: APIStatusError | None = None
            try:
                async for event in events:
                    yield event
            except APIStatusError as exc:
                if exc.status_code != 418 or attempt == 3:
                    raise
                retry_exc = exc
            else:
                return
            finally:
                await events.aclose()
            seen_retries.append(attempt)
            yield Retry(retry_exc, attempt, 0.0)
            events = call.open()

    def send(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx2.Response(418, text="teapot")
        return _reply("brewed")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client:
        model = republic.get_model(
            "openai:test",
            api_format="chat",
            http_client=client,
            max_retries=0,
            middlewares=[_observe_retries(outer_retries), custom_retry],
        )
        result = await model.chat("Tea?")

    assert result.text == "brewed"
    assert attempts == 3
    assert seen_retries == [1, 2]
    assert [r.attempt for r in outer_retries] == [1, 2]


async def test_custom_predicate_and_backoff() -> None:
    delays: list[float] = []
    responses = [
        httpx2.Response(200, json={"error": {"message": "overloaded"}}),
        _reply("recovered"),
    ]

    def custom_backoff(attempt: int, error: Exception) -> float:
        delays.append(0.01 * attempt)
        return 0.0

    retry = RetryMiddleware(
        max_retries=2,
        retry_predicate=lambda exc: isinstance(exc, APIResponseError),
        backoff=custom_backoff,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda req: responses.pop(0))) as client:
        model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[retry])
        result = await model.chat("Hi")

    assert result.text == "recovered"
    assert delays == [0.01]


async def test_retry_middleware_restarts_inner_middlewares() -> None:
    retry = RetryMiddleware(max_retries=3, retry_delay=0.0, max_retry_delay=0.0)
    attempts = 0
    seen_retries: list[Retry] = []

    async def observe_retries(call: Call) -> AsyncGenerator[CallEvent, None]:
        async for event in call.events:
            if isinstance(event, Retry):
                seen_retries.append(event)
            yield event

    async def fail_twice(call: Call) -> AsyncGenerator[CallEvent, None]:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise APIStatusError(503, f"transient failure {attempts}")
        async for event in call.events:
            yield event

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda req: _reply("survived"))) as client:
        model = republic.get_model(
            "openai:test",
            api_format="chat",
            http_client=client,
            middlewares=[observe_retries, retry, fail_twice],
        )
        assert (await model.chat("Hi")).text == "survived"

    assert attempts == 3
    assert [r.attempt for r in seen_retries] == [1, 2]


async def test_never_retries_after_first_non_retry_event() -> None:
    opens = 0

    async def source() -> AsyncGenerator[CallEvent, None]:
        nonlocal opens
        opens += 1
        yield TextDelta("partial")
        raise APITimeoutError("mid-stream timeout")

    retry = RetryMiddleware(max_retries=3, retry_delay=0.0, max_retry_delay=0.0)
    call = Call("openai", "stream", "test", source(), _open=source)
    received: list[CallEvent] = []
    with pytest.raises(APITimeoutError, match="mid-stream timeout"):
        async for event in retry(call):
            received.append(event)

    assert received == [TextDelta("partial")]
    assert opens == 1


async def test_single_use_call_without_open_factory_raises_runtime_error_on_retry() -> None:
    async def failing() -> AsyncGenerator[CallEvent, None]:
        raise APIStatusError(503, "down")
        yield Completed(republic.Response(republic.assistant("")))  # pragma: no cover

    retry = RetryMiddleware(max_retries=1, retry_delay=0.0, max_retry_delay=0.0)
    call = Call("openai", "chat", "test", failing())
    with pytest.raises(RuntimeError, match="cannot be opened more than once"):
        async for _ in retry(call):
            pass


async def test_operations_filter_skips_non_matching_operations() -> None:
    attempts = 0

    def send(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(503, text="down")

    retry = RetryMiddleware(max_retries=2, retry_delay=0.0, max_retry_delay=0.0, operations={"stream"})
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client:
        model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[retry])
        with pytest.raises(APIStatusError):
            await model.chat("Hi")

    assert attempts == 1


async def test_cancelled_during_backoff_propagates_without_opening_next_attempt() -> None:
    opens = 0
    retry_seen = asyncio.Event()

    async def source() -> AsyncGenerator[CallEvent, None]:
        nonlocal opens
        opens += 1
        raise APIStatusError(503, "down")
        yield Completed(republic.Response(republic.assistant("")))  # pragma: no cover

    retry = RetryMiddleware(max_retries=2, retry_delay=60.0, max_retry_delay=60.0)
    call = Call("openai", "chat", "test", source(), _open=source)

    async def consume() -> None:
        async for event in retry(call):
            if isinstance(event, Retry):
                retry_seen.set()

    task = asyncio.create_task(consume())
    await retry_seen.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert opens == 1

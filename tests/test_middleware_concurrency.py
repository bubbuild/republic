from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from typing import Any

import httpx2
import pytest

import republic
from republic.errors import APITimeoutError
from republic.events import CallEvent, Completed, TextDelta
from republic.middlewares import ConcurrencyLimitError, MiddlewareError
from republic.middlewares.concurrency import ConcurrencyLimitMiddleware
from republic.providers import Call
from tests.conftest import FakeService
from tests.test_middleware import Recording, reply


@pytest.mark.parametrize(
    ("parameter", "invalid"),
    [
        ("max_concurrency", [0, -1, 1.5, "1", None, True, False]),
        ("max_waiting", [-1, 1.5, "1", True, False]),
        ("queue_timeout", [0, -1, "1", True, False, float("nan"), float("inf"), -float("inf"), 10**1000]),
    ],
)
def test_invalid_configuration(parameter: str, invalid: list[Any]) -> None:
    for value in invalid:
        options: dict[str, Any] = {"max_concurrency": 1, parameter: value}
        with pytest.raises(ValueError, match=parameter):
            ConcurrencyLimitMiddleware(**options)


def test_extra_checked_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anyio", None)
    with pytest.raises(ImportError, match=r"ConcurrencyLimitMiddleware.*republic\[concurrency\]"):
        ConcurrencyLimitMiddleware(1)


async def test_limit_is_shared_by_chat_stream_and_embedding_models() -> None:
    limiter = ConcurrencyLimitMiddleware(2)
    started: asyncio.Queue[str] = asyncio.Queue()
    release_chat = asyncio.Event()

    async def send(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        model = body["model"]
        started.put_nowait(model)
        if model == "chat":
            await release_chat.wait()
        if model == "embed":
            return httpx2.Response(200, json={"data": [{"index": 0, "embedding": [0.5]}]})
        return reply(streaming=model == "stream")

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client:
        chat_model = republic.get_model("openai:chat", http_client=client, api_format="chat", middlewares=[limiter])
        stream_model = republic.get_model("openai:stream", http_client=client, api_format="chat", middlewares=[limiter])
        embedder = republic.get_embedding_model("openai:embed", http_client=client, middlewares=[limiter])
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks, stream_model.stream("Hi") as stream:
            assert await started.get() == "stream"
            chat = tasks.create_task(chat_model.chat("Hi"))
            assert await started.get() == "chat"
            embed = tasks.create_task(embedder.embed("Hi"))
            await asyncio.sleep(0)
            assert (limiter.max_concurrency, limiter.in_flight, limiter.waiting) == (2, 2, 1)
            assert started.empty()

            release_chat.set()
            assert (await chat).text == "ok"
            assert (await embed).vector == [0.5]
            assert await started.get() == "embed"
            assert (limiter.in_flight, limiter.waiting) == (1, 0)
            async for event in stream:
                if isinstance(event, Completed):
                    assert limiter.in_flight == 1
            assert limiter.in_flight == 0


async def test_slot_is_held_during_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter, recording = ConcurrencyLimitMiddleware(1, max_waiting=0), Recording()
    sleeping, resume = asyncio.Event(), asyncio.Event()
    attempts = 0
    sleep = asyncio.sleep

    async def pause(delay: float) -> None:
        if delay == 3:
            sleeping.set()
            await resume.wait()
        else:
            await sleep(delay)

    def send(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(503, headers={"Retry-After": "3"}) if attempts == 1 else reply()

    monkeypatch.setattr(asyncio, "sleep", pause)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client:
        model = republic.get_model(
            "openai:test",
            http_client=client,
            api_format="chat",
            middlewares=[recording, limiter],
            max_retry_delay=3,
        )
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            task = tasks.create_task(model.chat("Hi"))
            await sleeping.wait()
            [retry] = recording.retries
            assert recording.events[0] is retry
            assert (retry.attempt, retry.delay, limiter.in_flight) == (1, 3, 1)
            with pytest.raises(ConcurrencyLimitError, match="queue is full"):
                await model.chat("Overlapping")
            assert (attempts, limiter.waiting) == (1, 0)
            resume.set()
            assert (await task).text == "ok"
    assert (attempts, limiter.in_flight) == (2, 0)


async def test_early_stream_break_releases_on_context_exit_in_another_task(service: FakeService) -> None:
    limiter, recording = ConcurrencyLimitMiddleware(1, max_waiting=0), Recording()
    service.reply_events([{"choices": [{"delta": {"content": "hi"}}]}, "[DONE]"])
    service.reply_json({"choices": [{"message": {"content": "next"}}]})
    async with service.client() as client, AsyncExitStack() as stack:
        model = republic.get_model(
            "openai:test", api_format="chat", http_client=client, middlewares=[limiter, recording]
        )
        stream = await asyncio.create_task(stack.enter_async_context(model.stream("Hi")))

        async def consume_one() -> None:
            async for event in stream:
                assert event == TextDelta("hi")
                break

        await asyncio.create_task(consume_one())
        assert limiter.in_flight == 1
        with pytest.raises(ConcurrencyLimitError):
            await model.chat("Still full")
        await asyncio.create_task(stack.aclose())
        assert recording.outcomes == [(recording.calls[0], None, "closed")]
        assert limiter.in_flight == 0
        assert (await model.chat("Now free")).text == "next"


async def complete() -> AsyncGenerator[CallEvent, None]:
    yield Completed("done")


def limit_call(
    limiter: ConcurrencyLimitMiddleware,
    events: AsyncGenerator[CallEvent, None],
    *,
    operation: str = "chat",
) -> AsyncGenerator[CallEvent, None]:
    return limiter(Call("test", operation, "test", lambda: events))


async def collect(limiter: ConcurrencyLimitMiddleware) -> list[CallEvent]:
    async with aclosing(limit_call(limiter, complete())) as events:
        return [event async for event in events]


async def test_bounded_queue_and_slot_handoff() -> None:
    limiter = ConcurrencyLimitMiddleware(1, max_waiting=1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def wait_in_slot() -> AsyncGenerator[CallEvent, None]:
        entered.set()
        await release.wait()
        yield Completed("queued")

    async with (
        asyncio.timeout(5),
        aclosing(limit_call(limiter, complete())) as holder,
        aclosing(limit_call(limiter, wait_in_slot())) as queued,
        asyncio.TaskGroup() as tasks,
    ):
        assert await anext(holder) == Completed("done")
        task = tasks.create_task(anext(queued))
        await asyncio.sleep(0)
        assert (limiter.in_flight, limiter.waiting) == (1, 1)
        with pytest.raises(ConcurrencyLimitError, match="queue is full"):
            await collect(limiter)
        await holder.aclose()
        # Release has notified the waiter, but it has not run yet.
        with pytest.raises(ConcurrencyLimitError, match="queue is full"):
            await collect(limiter)
        await entered.wait()
        assert (limiter.in_flight, limiter.waiting) == (1, 0)
        release.set()
        assert await task == Completed("queued")
    assert (limiter.in_flight, limiter.waiting) == (0, 0)


async def test_spare_capacity_is_usable_during_slot_handoff() -> None:
    limiter = ConcurrencyLimitMiddleware(2, max_waiting=1)
    async with (
        asyncio.timeout(5),
        aclosing(limit_call(limiter, complete())) as first,
        aclosing(limit_call(limiter, complete())) as second,
        asyncio.TaskGroup() as tasks,
    ):
        await anext(first)
        await anext(second)
        queued = tasks.create_task(collect(limiter))
        await asyncio.sleep(0)
        assert (limiter.in_flight, limiter.waiting) == (2, 1)

        await first.aclose()
        await second.aclose()
        assert (limiter.in_flight, limiter.waiting) == (0, 1)
        # The queued call gets one slot; a new caller can still take the other.
        assert await collect(limiter) == [Completed("done")]
        assert limiter.waiting == 1
        assert await queued == [Completed("done")]


async def test_queue_timeout_is_local_and_frees_up_queue_capacity() -> None:
    limiter = ConcurrencyLimitMiddleware(1, max_waiting=1, queue_timeout=0.05)
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks, aclosing(limit_call(limiter, complete())) as holder:
        await anext(holder)
        with pytest.raises(ConcurrencyLimitError, match="Timed out") as caught:
            await collect(limiter)
        assert isinstance(caught.value, MiddlewareError)
        assert not isinstance(caught.value, APITimeoutError)
        assert (limiter.in_flight, limiter.waiting) == (1, 0)

        task = tasks.create_task(collect(limiter))
        await asyncio.sleep(0)
        assert limiter.waiting == 1
        await holder.aclose()
        assert await task == [Completed("done")]
    assert (limiter.in_flight, limiter.waiting) == (0, 0)


async def test_cancelling_queued_and_in_flight_calls_unblocks_next_waiter() -> None:
    limiter = ConcurrencyLimitMiddleware(1, max_waiting=2)
    entered = asyncio.Event()

    async def block() -> AsyncGenerator[CallEvent, None]:
        entered.set()
        await asyncio.Event().wait()
        yield Completed(None)

    async with asyncio.timeout(5), aclosing(limit_call(limiter, block())) as events, asyncio.TaskGroup() as tasks:
        holder = tasks.create_task(anext(events))
        await entered.wait()
        cancelled = tasks.create_task(collect(limiter))
        keep = tasks.create_task(collect(limiter))
        await asyncio.sleep(0)
        assert (limiter.in_flight, limiter.waiting) == (1, 2)

        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert (limiter.in_flight, limiter.waiting) == (1, 1)

        holder.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holder
        assert await keep == [Completed("done")]
    assert (limiter.in_flight, limiter.waiting) == (0, 0)


async def test_operations_filter_bypasses_full_limiter_and_preserves_downstream_error() -> None:
    limiter = ConcurrencyLimitMiddleware(1, operations={"chat"}, max_waiting=0, queue_timeout=1)
    failure = TimeoutError("downstream")

    async def fail() -> AsyncGenerator[CallEvent, None]:
        yield TextDelta("hi")
        raise failure

    async with aclosing(limit_call(limiter, complete())) as holder:
        await anext(holder)
        async with aclosing(limit_call(limiter, complete(), operation="embed")) as ignored:
            assert [event async for event in ignored] == [Completed("done")]
        assert (limiter.in_flight, limiter.waiting) == (1, 0)
        with pytest.raises(ConcurrencyLimitError):
            await collect(limiter)
    async with aclosing(limit_call(limiter, fail())) as events:
        assert await anext(events) == TextDelta("hi")
        with pytest.raises(TimeoutError) as caught:
            await anext(events)
        assert caught.value is failure
    assert await collect(limiter) == [Completed("done")]


def test_same_instance_can_be_reused_across_event_loops() -> None:
    limiter = ConcurrencyLimitMiddleware(1)
    assert (limiter.in_flight, limiter.waiting) == (0, 0)

    async def contend() -> None:
        async with (
            asyncio.timeout(5),
            asyncio.TaskGroup() as tasks,
            aclosing(limit_call(limiter, complete())) as holder,
        ):
            await anext(holder)
            first = tasks.create_task(collect(limiter))
            second = tasks.create_task(collect(limiter))
            await asyncio.sleep(0)
            assert (limiter.in_flight, limiter.waiting) == (1, 2)
            await holder.aclose()
            assert await first == await second == [Completed("done")]

    async def overlap() -> None:
        async with asyncio.timeout(5), aclosing(limit_call(limiter, complete())) as holder:
            await anext(holder)
            await asyncio.to_thread(asyncio.run, contend())
            assert (limiter.in_flight, limiter.waiting) == (1, 0)

    asyncio.run(contend())
    asyncio.run(overlap())
    assert (limiter.in_flight, limiter.waiting) == (0, 0)

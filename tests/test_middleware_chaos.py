"""Tests for seeded ChaosMiddleware."""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncGenerator
from typing import Any

import httpx2
import pytest

import republic
from republic.errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RepublicError,
    StreamIncompleteError,
    StreamNotFinishedError,
)
from republic.events import CallEvent, Completed, Retry, TextDelta
from republic.middlewares.chaos import ChaosMiddleware, ChaosStats
from republic.providers import Call
from tests.test_http_reliability import sse


def _reply(text: str = "ok", *, streaming: bool = False) -> httpx2.Response:
    if streaming:
        return sse([
            {"choices": [{"delta": {"content": text}}]},
            {"choices": [{"delta": {"content": "!"}}]},
            "[DONE]",
        ])
    return httpx2.Response(200, json={"choices": [{"message": {"content": text}}]})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"error_ratio": -0.01}, "error_ratio"),
        ({"error_ratio": 1.01}, "error_ratio"),
        ({"error_ratio": math.nan}, "error_ratio"),
        ({"error_ratio": math.inf}, "error_ratio"),
        ({"error_ratio": True}, "error_ratio"),
        ({"stream_error_ratio": -0.5}, "stream_error_ratio"),
        ({"truncate_ratio": 1.5}, "truncate_ratio"),
        ({"delay_ratio": False}, "delay_ratio"),
        ({"delay_range": (-0.1, 0.2)}, "delay_range"),
        ({"delay_range": (0.3, 0.1)}, "delay_range"),
        ({"delay_range": (0.0, math.inf)}, "delay_range"),
        ({"delay_range": (True, 1.0)}, "delay_range"),
        ({"faults": ()}, "faults"),
        ({"stream_faults": []}, "stream_faults"),
    ],
)
def test_validation_rejects_invalid_arguments(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ChaosMiddleware(**kwargs)


async def test_ratio_boundaries_never_and_always_inject() -> None:
    sent = 0

    def send(request: httpx2.Request) -> httpx2.Response:
        nonlocal sent
        sent += 1
        return _reply("ok")

    never = ChaosMiddleware(seed=0, error_ratio=0.0)
    always = ChaosMiddleware(seed=0, error_ratio=1.0)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client:
        ok_model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[never])
        for _ in range(10):
            assert (await ok_model.chat("Hi")).text == "ok"
        assert sent == 10
        assert never.stats == ChaosStats(calls=10)

        bad_model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[always])
        for _ in range(5):
            with pytest.raises(RepublicError, match="seed=0"):
                await bad_model.chat("Hi")
        # Pre-call chaos raises before sending HTTP requests
        assert sent == 10
        assert always.stats == ChaosStats(calls=5, injected_errors=5)


async def test_sub_percent_and_fractional_ratios_behave_proportionally() -> None:
    async def ok_events() -> AsyncGenerator[CallEvent, None]:
        yield Completed(republic.Response(republic.assistant("ok")))

    async def count(ratio: float, trials: int = 500) -> int:
        chaos = ChaosMiddleware(seed=0, error_ratio=ratio)
        failures = 0
        for _ in range(trials):
            try:
                async for _ in chaos(Call("openai", "chat", "test", lambda: ok_events())):
                    pass
            except RepublicError:
                failures += 1
        return failures

    assert await count(0.0, 50) == 0
    assert await count(1.0, 50) == 50
    sub_percent = await count(0.02, 500)
    assert 0 < sub_percent < 500
    assert await count(0.25, 500) > await count(0.05, 500)


async def test_seed_reproducibility_and_reset() -> None:
    async def run_sequence(chaos: ChaosMiddleware) -> list[tuple[str, str]]:
        outcomes: list[tuple[str, str]] = []
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda req: _reply("ok"))) as client:
            model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[chaos])
            for _ in range(25):
                try:
                    result = await model.chat("Hi")
                    outcomes.append(("ok", result.text))
                except RepublicError as exc:
                    outcomes.append((type(exc).__name__, str(exc)))
        return outcomes

    first = ChaosMiddleware(seed="tck-seed-42", error_ratio=0.5)
    second = ChaosMiddleware(seed="tck-seed-42", error_ratio=0.5)
    seq1 = await run_sequence(first)
    seq2 = await run_sequence(second)
    assert seq1 == seq2
    assert any(kind == "ok" for kind, _ in seq1)
    assert any(kind != "ok" for kind, _ in seq1)

    first.reset()
    assert first.stats == ChaosStats()
    assert await run_sequence(first) == seq1

    # Auto-generated seed is exposed and reproduces identically
    auto = ChaosMiddleware(error_ratio=0.5)
    assert isinstance(auto.seed, int)
    auto_seq = await run_sequence(auto)
    reproduced = ChaosMiddleware(seed=auto.seed, error_ratio=0.5)
    assert await run_sequence(reproduced) == auto_seq


async def test_stream_error_ratio_faults_mid_stream_and_closes_downstream() -> None:
    closed = False

    async def source() -> AsyncGenerator[CallEvent, None]:
        nonlocal closed
        try:
            yield TextDelta("a")
            yield TextDelta("b")
            yield Completed(republic.Response(republic.assistant("ab")))
        finally:
            closed = True

    chaos = ChaosMiddleware(
        seed=7,
        stream_error_ratio=1.0,
        stream_faults=[lambda _rng, _call: StreamIncompleteError("mid-stream boom")],
    )
    with pytest.raises(StreamIncompleteError, match="mid-stream boom"):
        async for _ in chaos(Call("openai", "stream", "test", lambda: source())):
            pass

    assert closed is True
    assert chaos.stats == ChaosStats(calls=1, injected_stream_errors=1)


async def test_truncate_ratio_drops_remaining_stream_events_and_closes_downstream() -> None:
    closed = False

    async def source() -> AsyncGenerator[CallEvent, None]:
        nonlocal closed
        try:
            yield TextDelta("part1")
            yield Completed(republic.Response(republic.assistant("part1")))
        finally:
            closed = True

    chaos = ChaosMiddleware(seed=1, truncate_ratio=1.0)
    events = [event async for event in chaos(Call("openai", "stream", "test", lambda: source()))]
    assert events == []
    assert closed is True
    assert chaos.stats == ChaosStats(calls=1, truncated_streams=1)

    # Through a real Republic stream, truncation leaves stream unfinished
    chaos_stream = ChaosMiddleware(seed=1, truncate_ratio=1.0)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda req: _reply("hi", streaming=True))) as client:
        model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[chaos_stream])
        async with model.stream("Hi") as stream:
            collected = [event async for event in stream]
        assert collected == []
        with pytest.raises(StreamNotFinishedError):
            _ = stream.response


async def test_delay_ratio_injects_seeded_delays(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    chaos = ChaosMiddleware(seed=99, delay_ratio=1.0, delay_range=(0.1, 0.3))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda req: _reply("hi", streaming=True))) as client:
        model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[chaos])
        async with model.stream("Hi") as stream:
            events = [event async for event in stream]

    # 1 pre-call delay + 1 delay per non-Retry stream event (TextDelta, TextDelta, Completed)
    assert len(sleeps) == 1 + len(events)
    assert all(0.1 <= delay <= 0.3 for delay in sleeps)
    assert chaos.stats.injected_delays == len(sleeps)


async def test_retry_events_pass_through_without_rolling_stream_chaos() -> None:
    async def source() -> AsyncGenerator[CallEvent, None]:
        yield Retry(APIStatusError(503, "temp"), attempt=1, delay=0.0)
        yield TextDelta("hello")
        yield Completed(republic.Response(republic.assistant("hello")))

    chaos = ChaosMiddleware(seed=1, stream_error_ratio=1.0)
    gen = chaos(Call("openai", "stream", "test", lambda: source()))
    first = await anext(gen)
    assert isinstance(first, Retry)
    with pytest.raises((StreamIncompleteError, APIConnectionError, APITimeoutError), match="seed=1"):
        await anext(gen)


async def test_custom_faults_and_operations_filter() -> None:
    calls_seen: list[str] = []

    def make_fault(_rng: Any, call: Call) -> BaseException:
        calls_seen.append(f"{call.provider}:{call.operation}:{call.model}")
        return APIConnectionError("custom fault")

    chaos = ChaosMiddleware(seed=3, error_ratio=1.0, faults=[make_fault], operations={"chat"})
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda req: _reply("ok"))) as client:
        model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[chaos])
        with pytest.raises(APIConnectionError, match="custom fault"):
            await model.chat("Hi")

        # list_models is outside operations={"chat"}, so passes through untouched
        provider = republic.get_provider("openai", http_client=client, middlewares=[chaos])
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda req: httpx2.Response(200, json={"data": []}))
        ) as list_client:
            provider = republic.get_provider("openai", http_client=list_client, middlewares=[chaos])
            assert await provider.list_models() == []

    assert calls_seen == ["openai:chat:test"]
    assert chaos.stats == ChaosStats(calls=1, injected_errors=1)

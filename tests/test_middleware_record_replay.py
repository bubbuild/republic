from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel

import republic
from republic import (
    Audio,
    BuiltinToolCall,
    Citation,
    Document,
    EmbeddingResponse,
    Image,
    ImageResponse,
    Message,
    ModelInfo,
    ProviderData,
    Reasoning,
    Response,
    Text,
    TokenUsage,
    ToolCall,
    Video,
)
from republic.decisions import ChoiceAnswer, DecisionResponse, NoulAnswer, ScoreAnswer
from republic.errors import APIConnectionError, APIResponseError, APIStatusError, APITimeoutError, StreamIncompleteError
from republic.events import (
    BuiltinToolCallReady,
    CallEvent,
    CitationAdded,
    Completed,
    ImageReady,
    ReasoningDelta,
    RefusalDelta,
    Retry,
    TextDelta,
    ToolCallDelta,
    ToolCallReady,
    UsageDelta,
)
from republic.history import InMemoryHistory
from republic.middlewares import (
    DEFAULT_SCRUBBED_HEADERS,
    MiddlewareError,
    RecordReplayMiddleware,
    RecordReplayMode,
    ReplayError,
    RetryMiddleware,
    record_replay,
)
from republic.providers import Call
from tests.test_middleware import reply


async def scripted(*events: CallEvent, error: BaseException | None = None) -> AsyncGenerator[CallEvent, None]:
    for event in events:
        yield event
    if error is not None:
        raise error


async def forbidden_events() -> AsyncGenerator[CallEvent, None]:
    yield pytest.fail("Replay consumed live events")


def forbidden_request(request: httpx2.Request) -> httpx2.Response:
    raise AssertionError(f"Replay sent an HTTP request: {request.url}")


async def consume(middleware: RecordReplayMiddleware, call: Call) -> list[CallEvent]:
    return [event async for event in middleware(call)]


async def chat_event(
    middleware: RecordReplayMiddleware,
    text: str | None = None,
    *,
    provider: str = "openai",
    operation: str = "chat",
    model: str = "example",
) -> list[CallEvent]:
    return await consume(
        middleware,
        Call(
            provider,
            operation,
            model,
            lambda: forbidden_events() if text is None else scripted(Completed(Response(republic.assistant(text)))),
        ),
    )


@pytest.mark.parametrize("file_backed", [False, True])
async def test_round_trip_for_all_operations_and_events(tmp_path: Path, file_backed: bool) -> None:
    path = tmp_path / "nested" / "calls.jsonl" if file_backed else None
    usage = TokenUsage(input_tokens=11, output_tokens=6, reasoning_tokens=2, cached_tokens=4, cache_write_tokens=1)
    headers = {"x-request-id": "req", "x-other": "keep"}
    inline = Image("image/png", b"\x00\xff", detail="high")
    remote = Image("image/jpeg", url="https://example.test/photo", detail="low")
    tool = ToolCall("tool-id", "weather", '{"city":"北京"}', MappingProxyType({"thoughtSignature": "signature"}))
    builtin = BuiltinToolCall(
        "web_search", MappingProxyType({"query": "weather"}), [{"url": "https://example.test"}], "b1"
    )
    citation = Citation("https://example.test", "Forecast", "Sunny")
    message = Message(
        "assistant",
        (
            Text("天气"),
            Reasoning("Checked a source"),
            inline,
            Audio("audio/wav", b"audio"),
            Video("video/mp4", url="https://example.test/video"),
            Document("application/pdf", b"pdf", filename="report.pdf"),
            ProviderData("responses", {"encrypted_content": "opaque"}),
        ),
        tool_calls=(tool,),
    )
    chat = Response(
        message,
        usage,
        output={"answer": ["sunny", False, None]},
        finish_reason="tool_calls",
        refusal="partially refused",
        citations=(citation,),
        builtin_tool_calls=(builtin,),
        id="chat-id",
        model="served-model",
        request_id="req",
        headers=headers,
    )
    stream: list[CallEvent] = [
        TextDelta("天"),
        ReasoningDelta("check"),
        RefusalDelta("can't"),
        ToolCallDelta(tool.id, tool.name, '{"city":'),
        UsageDelta(usage),
        ImageReady(inline),
        ImageReady(remote),
        ToolCallReady(tool),
        BuiltinToolCallReady(builtin),
        CitationAdded(citation),
        Completed(chat),
    ]
    images = ImageResponse([inline, remote], ["rewritten", None], usage, "req", headers)
    decision = DecisionResponse(
        {
            "yes": NoulAnswer(0.8, confidence=0.9),
            "pick": ChoiceAnswer("a", MappingProxyType({"a": 0.7, "b": 0.3}), 0.8),
            "rate": ScoreAnswer(1.7, {"0": 0.1, "2": 0.9}, 0.7, {"0": "low", "2": "high"}),
        },
        usage,
        "type-model",
        "req",
        headers,
    )
    recordings: list[tuple[str, str, str | None, list[CallEvent]]] = [
        ("openai", "chat", "example", [Completed(chat)]),
        ("openai", "stream", "example", stream),
        (
            "openai",
            "embed",
            "example",
            [Completed(EmbeddingResponse([[0.75, -0.2], [1.0]], usage, "v2", "req", headers))],
        ),
        ("openai", "generate", "example", [Completed(images)]),
        ("openai", "edit", "example", [Completed(images)]),
        ("typesafe", "decide", "example", [Completed(decision)]),
        ("openai", "list_models", None, [Completed([ModelInfo("1", "One", {"context": 8000}), ModelInfo("2")])]),
        ("openai", "list_models", None, [Completed([])]),
    ]

    recorder = RecordReplayMiddleware(path, mode="record" if file_backed else "auto")
    for provider, operation, model, expected in recordings:
        assert (
            await consume(recorder, Call(provider, operation, model, lambda expected=expected: scripted(*expected)))
            == expected
        )
    assert recorder.recorded_count == len(recordings)
    if path is not None:
        text = path.read_text(encoding="utf-8")
        assert "天气" in text
        rows = [json.loads(line) for line in text.splitlines()]
        assert [(row["version"], row["operation"], row["key"], row["error"]) for row in rows] == [
            (1, operation, None, None) for _, operation, _, _ in recordings
        ]
        replay = RecordReplayMiddleware(str(path), mode="replay")
        assert replay.recorded_count == 0
    else:
        replay = recorder
        replay.rewind()
    assert replay.remaining == len(recordings)
    for provider, operation, model, expected in recordings:
        events = await consume(replay, Call(provider, operation, model, lambda: forbidden_events()))
        assert events == expected
        # Dataclass equality intentionally ignores ToolCall metadata.
        if operation in {"chat", "stream"}:
            completed = events[-1]
            assert isinstance(completed, Completed)
            assert completed.response.message.to_dict() == message.to_dict()
        if operation == "stream":
            [ready] = [event for event in events if isinstance(event, ToolCallReady)]
            assert ready.call.metadata == tool.metadata
    replay.assert_exhausted()


@pytest.mark.parametrize("streaming", [False, True])
async def test_public_model_replays_without_http(tmp_path: Path, streaming: bool) -> None:
    path = tmp_path / "calls.jsonl"
    recorder = RecordReplayMiddleware(path, mode="record")

    async def run(middleware: RecordReplayMiddleware, transport: httpx2.MockTransport) -> tuple[Any, list[Any]]:
        async with httpx2.AsyncClient(transport=transport) as client:
            model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[middleware])
            if not streaming:
                return await model.chat("Hi"), []
            async with model.stream("Hi") as stream:
                events = [event async for event in stream]
            return stream.response, events

    live = await run(recorder, httpx2.MockTransport(lambda request: reply(streaming=streaming)))
    replay = RecordReplayMiddleware(path, mode="replay")
    assert await run(replay, httpx2.MockTransport(forbidden_request)) == live
    replay.assert_exhausted()


@dataclass
class Inventory:
    passed: int


@pytest.mark.parametrize("streaming", [False, True])
async def test_public_replay_validates_output_and_writes_history(tmp_path: Path, streaming: bool) -> None:
    path = tmp_path / "inventory.jsonl"
    prompt = "Report that seven demo items passed inspection."

    async def run(middleware: RecordReplayMiddleware, transport: httpx2.MockTransport, *, live: bool) -> None:
        history = InMemoryHistory()
        async with httpx2.AsyncClient(transport=transport) as client:
            model = republic.get_model(
                "openai:test", api_format="chat", http_client=client, history=history, middlewares=[middleware]
            )
            if streaming:
                async with model.stream(prompt, output_schema=Inventory) as stream:
                    assert stream.request_id == "req_1"
                    assert ("authorization" in stream.headers) == live
                    events = [event async for event in stream]
                completed = events[-1]
                assert isinstance(completed, Completed)
                assert completed.response is stream.response
                response = stream.response
            else:
                response = await model.chat(prompt, output_schema=Inventory)
            assert isinstance(response.output, Inventory)
            assert response.output.passed == 7
        assert await history.read() == [republic.user(prompt), response.message]

    response = reply('{"passed":7}', streaming=streaming)
    response.headers["authorization"] = "secret-unpublished"
    recording = RecordReplayMiddleware(path, mode="record")
    await run(recording, httpx2.MockTransport(lambda request: response), live=True)
    assert "secret-unpublished" not in path.read_text()
    cassette = json.loads(path.read_text())
    assert cassette["events"][-1]["event"]["response"]["output"] is None
    replay = RecordReplayMiddleware(path, mode="replay")
    await run(replay, httpx2.MockTransport(forbidden_request), live=False)
    replay.assert_exhausted()


async def test_public_replay_keeps_partial_events_before_truncation(tmp_path: Path) -> None:
    path = tmp_path / "truncated.jsonl"
    recording = RecordReplayMiddleware(path, mode="record")

    async def run(middleware: RecordReplayMiddleware, transport: httpx2.MockTransport) -> list[CallEvent]:
        async with httpx2.AsyncClient(transport=transport) as client:
            history = InMemoryHistory()
            model = republic.get_model(
                "openai:test", api_format="chat", http_client=client, history=history, middlewares=[middleware]
            )
            events: list[CallEvent] = []
            async with model.stream("Hi") as stream:
                assert stream.request_id == "req_1"
                with pytest.raises(StreamIncompleteError) as caught:
                    async for event in stream:
                        events.append(event)
                assert caught.value.request_id == "req_1"
            assert await history.read() == []
            return events

    live = await run(recording, httpx2.MockTransport(lambda request: reply("partial", streaming=True, complete=False)))
    assert live[0] == TextDelta("partial")
    replay = RecordReplayMiddleware(path, mode="replay")
    assert await run(replay, httpx2.MockTransport(forbidden_request)) == live
    replay.assert_exhausted()


async def test_replayed_post_open_timeout_does_not_retry(tmp_path: Path) -> None:
    path = tmp_path / "timeout.jsonl"
    error = APITimeoutError("Timed out reading the stream", after_response=True)
    recording = RecordReplayMiddleware(path, mode="record")
    with pytest.raises(APITimeoutError):
        await consume(recording, Call("openai", "stream", "test", lambda: scripted(error=error)))

    replay = RecordReplayMiddleware(path, mode="replay")
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(forbidden_request)) as client:
        model = republic.get_model(
            "openai:test",
            api_format="chat",
            http_client=client,
            middlewares=[RetryMiddleware(max_retries=1, retry_delay=0), replay],
        )
        with pytest.raises(APITimeoutError, match="reading the stream"):
            async with model.stream("Hi"):
                pytest.fail("Expected the recorded error before the first event")
    replay.assert_exhausted()


async def test_modes_and_append_to_a_file_without_a_final_newline(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    with pytest.raises(ReplayError, match=r"No recording.*example"):
        await chat_event(RecordReplayMiddleware(path, mode="replay"))
    assert not path.exists()

    recorder = RecordReplayMiddleware(path, mode="record")
    first = await chat_event(recorder, "first")
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    second = await chat_event(recorder, "second")
    assert recorder.recorded_count == 2

    auto = RecordReplayMiddleware(path)
    assert await chat_event(auto) == first
    other = await chat_event(auto, "other", model="other")
    assert auto.recorded_count == 1 and auto.remaining == 1
    assert await chat_event(auto) == second
    auto.assert_exhausted()
    auto.rewind()
    assert await chat_event(auto, model="other") == other
    assert auto.remaining == 2
    with pytest.raises(ReplayError, match="2 unconsumed"):
        auto.assert_exhausted()

    original = path.read_bytes()
    rewrite = RecordReplayMiddleware(path, mode="rewrite")
    assert path.read_bytes() == original
    new1 = await chat_event(rewrite, "replacement")
    new2 = await chat_event(rewrite, "appended")
    assert rewrite.recorded_count == 2
    assert len(path.read_text().splitlines()) == 2
    replayer = RecordReplayMiddleware(path, mode="replay")
    assert await chat_event(replayer) == new1
    assert await chat_event(replayer) == new2
    replayer.assert_exhausted()


async def test_auto_records_repeated_in_memory_calls_until_rewound() -> None:
    auto = RecordReplayMiddleware(match_order=True)
    first = await chat_event(auto, "first")
    second = await chat_event(auto, "second")
    assert auto.recorded_count == 2
    assert auto.remaining == 0
    auto.rewind()
    assert await chat_event(auto) == first
    assert await chat_event(auto) == second
    auto.assert_exhausted()


async def test_unordered_replay_preserves_fifo_per_identity_and_context_key() -> None:
    context = ContextVar("test_key", default="one")
    middleware = RecordReplayMiddleware(key_fn=lambda call: context.get())
    first = await chat_event(middleware, "first")
    second = await chat_event(middleware, "second")
    provider = await chat_event(middleware, "provider", provider="other")
    stream = await chat_event(middleware, "stream", operation="stream")
    model = await chat_event(middleware, "model", model="different")
    token = context.set("two")
    try:
        custom = await chat_event(middleware, "custom key")
        middleware.rewind()
        assert await chat_event(middleware) == custom
    finally:
        context.reset(token)
    assert await chat_event(middleware, model="different") == model
    assert await chat_event(middleware, operation="stream") == stream
    assert await chat_event(middleware, provider="other") == provider
    assert await chat_event(middleware) == first
    assert await chat_event(middleware) == second
    middleware.assert_exhausted()


@pytest.mark.parametrize("mode", ["replay", "auto"])
async def test_strict_order_mismatch_does_not_consume_the_next_entry(tmp_path: Path, mode: RecordReplayMode) -> None:
    path = tmp_path / "order.jsonl"
    recorder = RecordReplayMiddleware(path, mode="record")
    first = await chat_event(recorder, "first", model="alpha")
    second = await chat_event(recorder, "second", model="beta")
    replay = RecordReplayMiddleware(path, mode=mode, match_order=True)
    with pytest.raises(ReplayError, match=r"expected.*alpha.*got.*beta"):
        await chat_event(replay, model="beta")
    assert replay.remaining == 2
    assert await chat_event(replay, model="alpha") == first
    assert await chat_event(replay, model="beta") == second
    replay.assert_exhausted()


@pytest.fixture
def sensitive_headers() -> dict[str, str]:
    return {name.title(): f"secret-{name}" for name in DEFAULT_SCRUBBED_HEADERS} | {
        "X-Request-ID": "req",
        "Retry-After": "2",
    }


@pytest.mark.parametrize(
    "make_error",
    [
        partial(APIStatusError, 429, "rate limited"),
        partial(APIStatusError, 503, "unavailable"),
        partial(APITimeoutError, "timed out"),
        partial(APIConnectionError, "disconnected"),
        partial(StreamIncompleteError, "no completion signal"),
        partial(APIResponseError, "provider error"),
    ],
)
async def test_terminal_api_errors_round_trip(
    tmp_path: Path, sensitive_headers: dict[str, str], make_error: Callable[..., Exception]
) -> None:
    path = tmp_path / "errors.jsonl"
    recorder = RecordReplayMiddleware(path, mode="record")
    error = make_error(headers=sensitive_headers)
    error_type = type(error)
    delta = TextDelta("partial output")
    call = Call("openai", "stream", "example", lambda: scripted(delta, error=error))
    with pytest.raises(error_type) as live:
        await consume(recorder, call)
    assert live.value is error
    assert recorder.recorded_count == 1
    assert "secret-" not in path.read_text()

    replayer = RecordReplayMiddleware(path, mode="replay")
    call = Call("openai", "stream", "example", lambda: forbidden_events())
    async with aclosing(replayer(call)) as replay:
        assert await anext(replay) == delta
        with pytest.raises(error_type) as caught:
            await anext(replay)
    assert type(caught.value) is type(error)
    assert str(caught.value) == str(error)
    assert vars(caught.value) == vars(error) | {"headers": {"x-request-id": "req", "retry-after": "2"}}
    replayer.assert_exhausted()


@pytest.mark.parametrize("record_retries", [False, True])
async def test_retry_events_can_be_omitted_without_changing_the_live_call(
    tmp_path: Path, sensitive_headers: dict[str, str], record_retries: bool
) -> None:
    path = tmp_path / "retry.jsonl"
    recorder = RecordReplayMiddleware(path, mode="record", record_retries=record_retries)
    retries = [
        Retry(APIStatusError(429, "slow down", headers=sensitive_headers), 1, 2.0),
        Retry(ValueError("broken"), 2, 1),
    ]
    completed = Completed(Response(republic.assistant("recovered")))
    call = Call("openai", "chat", "example", lambda: scripted(*retries, completed))
    assert await consume(recorder, call) == [*retries, completed]
    assert "secret-" not in path.read_text()

    replay = await chat_event(RecordReplayMiddleware(path, mode="replay"))
    assert replay[-1] == completed
    if not record_retries:
        assert replay == [completed]
        return
    first, second, _ = replay
    assert isinstance(first, Retry) and isinstance(first.error, APIStatusError)
    assert (first.error.status_code, first.error.body, first.attempt, first.delay) == (429, "slow down", 1, 2.0)
    assert first.error.headers == {"x-request-id": "req", "retry-after": "2"}
    assert isinstance(second, Retry)
    assert (str(second.error), second.attempt, second.delay) == ("broken", 2, 1)
    [entry] = path.read_text().splitlines()
    assert json.loads(entry)["events"][1]["event"]["error"]["name"] == "ValueError"


@pytest.mark.parametrize("error", [ValueError("local"), MiddlewareError("local"), APITimeoutError("offline")])
async def test_unrecorded_errors_leave_no_partial_entry(tmp_path: Path, error: Exception) -> None:
    path = tmp_path / "errors.jsonl"
    recorder = RecordReplayMiddleware(path, record_errors=not isinstance(error, APITimeoutError))
    call = Call("openai", "stream", "example", lambda: scripted(TextDelta("partial"), error=error))
    with pytest.raises(type(error)) as caught:
        await consume(recorder, call)
    assert caught.value is error
    assert recorder.recorded_count == 0
    assert not path.exists()


async def test_cancelling_live_iteration_leaves_no_partial_entry(tmp_path: Path) -> None:
    waiting = asyncio.Event()

    async def live() -> AsyncGenerator[CallEvent, None]:
        yield TextDelta("partial")
        waiting.set()
        await asyncio.Future[None]()

    path = tmp_path / "cancelled.jsonl"
    recorder = RecordReplayMiddleware(path)
    task = asyncio.create_task(consume(recorder, Call("openai", "stream", "example", lambda: live())))
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    recorder.rewind()
    assert recorder.remaining == recorder.recorded_count == 0
    assert not path.exists()


async def test_leaving_a_live_stream_early_does_not_rewrite_the_cassette(tmp_path: Path) -> None:
    path = tmp_path / "closed.jsonl"
    path.write_text("stale\n")
    recorder = RecordReplayMiddleware(path, mode="rewrite")
    transport = httpx2.MockTransport(lambda request: reply(streaming=True))
    async with httpx2.AsyncClient(transport=transport) as client:
        model = republic.get_model("openai:test", api_format="chat", http_client=client, middlewares=[recorder])
        async with model.stream("Hi") as stream:
            async for event in stream:
                assert event == TextDelta("ok")
                break
    recorder.rewind()
    assert recorder.remaining == recorder.recorded_count == 0
    assert path.read_text() == "stale\n"


async def test_custom_header_scrub_list_and_entry_scrubber(tmp_path: Path) -> None:
    path = tmp_path / "scrubbed.jsonl"
    headers = {"X-Personal": "remove", "X-Keep": "keep", "X-REQUEST-ID": "req"}
    observed: list[Mapping[str, str]] = []

    def scrub(entry: dict[str, Any]) -> dict[str, Any]:
        response = entry["events"][0]["event"]["response"]
        observed.append(response["headers"])
        assert response["message"]["content"] == "sensitive output"
        response["output"]["nested"]["personal_data"] = "redacted"
        response["message"]["content"] = "redacted"
        return {**entry, "scrubbed": True}

    recorder = RecordReplayMiddleware(path, scrub_headers={"x-PERSONAL"}, scrubber=scrub)
    live = Response(
        republic.assistant("sensitive output"),
        output={"nested": {"personal_data": "value"}},
        headers=headers,
        request_id="req",
    )
    assert await consume(recorder, Call("openai", "chat", "example", lambda: scripted(Completed(live)))) == [
        Completed(live)
    ]
    assert live.output == {"nested": {"personal_data": "value"}}
    assert live.text == "sensitive output"
    assert observed == [{"x-keep": "keep", "x-request-id": "req"}]
    saved = path.read_text()
    assert "sensitive output" not in saved
    assert json.loads(saved)["scrubbed"] is True
    assert await chat_event(RecordReplayMiddleware(path, mode="replay")) == [
        Completed(
            replace(
                live,
                message=republic.assistant("redacted"),
                output={"nested": {"personal_data": "redacted"}},
                headers=observed[0],
            )
        )
    ]


async def test_replay_timing_includes_the_terminal_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "timing.jsonl"
    ticks = iter([100.0, 102.0, 105.0, 109.0])
    recorder = RecordReplayMiddleware(path, clock=lambda: next(ticks))
    error = StreamIncompleteError("ended")
    events = [TextDelta("one"), TextDelta("two")]
    with pytest.raises(StreamIncompleteError):
        await consume(recorder, Call("openai", "stream", "example", lambda: scripted(*events, error=error)))
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(record_replay.asyncio, "sleep", sleep)
    for scale, expected in [(0.5, [1, 1.5, 2]), (0.0, [])]:
        replay = RecordReplayMiddleware(path, mode="replay", replay_timing=True, timing_scale=scale)
        async with aclosing(replay(Call("openai", "stream", "example", lambda: forbidden_events()))) as playback:
            assert await anext(playback) == events[0]
            assert delays == expected[:1]
            assert await anext(playback) == events[1]
            assert delays == expected[:2]
            with pytest.raises(StreamIncompleteError, match="ended"):
                await anext(playback)
        assert delays == expected
        delays.clear()


async def test_operations_filter_bypasses_matching_and_recording(tmp_path: Path) -> None:
    path = tmp_path / "filtered.jsonl"

    def key(call: Call) -> str:
        assert call.operation == "chat"
        return "only-chat"

    recorder = RecordReplayMiddleware(path, operations=["chat"], key_fn=key)
    expected = await chat_event(recorder, "chat")
    await chat_event(recorder, "live stream", operation="stream")
    assert recorder.recorded_count == 1
    replay = RecordReplayMiddleware(path, operations=["chat"], key_fn=key, mode="replay")
    assert await chat_event(replay, "live again", operation="stream") == [
        Completed(Response(republic.assistant("live again")))
    ]
    assert replay.remaining == 1
    assert await chat_event(replay) == expected
    replay.assert_exhausted()


class StructuredOutput(BaseModel):
    day: date


async def test_structured_output_replays_as_json_data_and_cannot_mutate_cassette() -> None:
    auto = RecordReplayMiddleware()
    response = Response(republic.assistant("structured"), output=StructuredOutput(day=date(2026, 12, 2)))
    assert await consume(auto, Call("openai", "chat", "example", lambda: scripted(Completed(response)))) == [
        Completed(response)
    ]
    auto.rewind()
    [first] = await chat_event(auto)
    assert isinstance(first, Completed)
    assert first.response.output == {"day": "2026-12-02"}
    first.response.output["day"] = "changed"
    auto.rewind()
    assert await chat_event(auto) == [Completed(replace(response, output={"day": "2026-12-02"}))]


async def test_unserializable_output_is_rejected() -> None:
    recorder = RecordReplayMiddleware()
    response = Response(republic.assistant("structured"), output=object())
    with pytest.raises(ReplayError, match=r"Response\.output.*JSON-serializable"):
        await consume(recorder, Call("openai", "chat", "example", lambda: scripted(Completed(response))))
    assert recorder.recorded_count == 0


@pytest.mark.parametrize("timing_scale", [-1, True, float("inf"), float("nan"), 10**400])
def test_invalid_timing_scale_is_rejected(timing_scale: float) -> None:
    with pytest.raises(ValueError, match="timing_scale"):
        RecordReplayMiddleware(timing_scale=timing_scale)


def test_invalid_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="mode"):
        RecordReplayMiddleware(mode="invalid")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (b"{bad json", r"line 2"),
        (b'{"version":2}', r"line 2.*version.*2"),
        (b'{"version":NaN}', r"line 2.*Invalid JSON constant"),
        (b"\xff", r"line 2.*utf-8"),
    ],
)
def test_malformed_cassette_reports_line_number(tmp_path: Path, line: bytes, message: str) -> None:
    path = tmp_path / "malformed.jsonl"
    path.write_bytes(b" \n" + line)
    with pytest.raises(ReplayError, match=message):
        RecordReplayMiddleware(path, mode="replay")

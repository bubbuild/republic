from __future__ import annotations

import asyncio
import importlib
import logging
import runpy
import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing, nullcontext
from types import SimpleNamespace

import httpx2
import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import Histogram, InMemoryMetricReader, Metric, Sum
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

import republic
from republic import TokenUsage
from republic.errors import APIStatusError, StreamIncompleteError
from republic.events import CallEvent, Completed, Retry, TextDelta, ToolCallDelta, UsageDelta
from republic.middlewares import observe
from republic.middlewares.observe import CallInfo, CallRecord, LoggingObserver, ObserveMiddleware, OTelObserver
from republic.providers import Call
from tests.conftest import FakeService
from tests.test_http_reliability import sse


async def emit(*events: CallEvent, error: Exception | None = None) -> AsyncGenerator[CallEvent, None]:
    for event in events:
        yield event
    if error is not None:
        raise error


async def collect(events: AsyncGenerator[CallEvent, None]) -> list[CallEvent]:
    async with aclosing(events):
        return [event async for event in events]


@pytest.mark.parametrize("operation", ["chat", "stream", "embed", "list_models"])
async def test_observe_public_operations(operation: str, service: FakeService) -> None:
    records: list[CallRecord] = []
    middleware = ObserveMiddleware([records.append])
    usage = {"prompt_tokens": 5, "completion_tokens": 2}
    async with service.client() as client:
        provider = republic.get_provider("openai", http_client=client, api_format="chat", middlewares=[middleware])
        if operation == "chat":
            service.reply_json({"choices": [{"message": {"content": "ok"}}], "usage": usage})
            assert (await provider.get_model("test").chat("Hi")).text == "ok"
        elif operation == "stream":
            service.reply_events([{"choices": [{"delta": {"content": "ok"}}], "usage": usage}, "[DONE]"])
            async with provider.get_model("test").stream("Hi") as stream:
                events = [event async for event in stream]
                assert any(isinstance(event, UsageDelta) for event in events)
                assert stream.text == "ok"
        elif operation == "embed":
            service.reply_json({"data": [{"index": 0, "embedding": [0.5]}], "usage": {"prompt_tokens": 5}})
            assert (await provider.get_embedding_model("test").embed("Hi")).vector == [0.5]
        else:
            service.reply_json({"data": [{"id": "test"}]})
            assert [model.id for model in await provider.list_models()] == ["test"]
    [record] = records
    assert (record.provider, record.operation, record.model) == (
        "openai",
        operation,
        None if operation == "list_models" else "test",
    )
    assert record.outcome == "completed"
    assert (record.time_to_first_output is not None) == (operation == "stream")
    assert (
        record.usage
        == {
            "chat": TokenUsage(input_tokens=5, output_tokens=2),
            "stream": TokenUsage(input_tokens=5, output_tokens=2),
            "embed": TokenUsage(input_tokens=5),
            "list_models": None,
        }[operation]
    )
    assert not record.usage_is_partial
    assert record.error_type is None
    assert middleware.in_flight == 0


async def test_stream_timing_and_authoritative_usage() -> None:
    records: list[CallRecord] = []
    now = 10.0
    middleware = ObserveMiddleware([records.append], clock=lambda: now)
    final_usage = TokenUsage(input_tokens=3, output_tokens=4)
    reply = SimpleNamespace(usage=final_usage, request_id="req-success", status_code=201)
    expected = [
        Retry(APIStatusError(429, "busy"), 1, 0.25),
        Retry(APIStatusError(503, "busy"), 2, 0.5),
        UsageDelta(TokenUsage(input_tokens=100)),
        TextDelta("first output"),
        TextDelta("second output"),
        Completed(reply),
    ]

    async def source() -> AsyncGenerator[CallEvent, None]:
        nonlocal now
        for event in expected:
            now += 1.0
            yield event
        now += 2.0

    observed = await collect(middleware(Call("openai", "stream", "test", lambda: source())))
    assert len(observed) == len(expected)
    assert all(actual is event for actual, event in zip(observed, expected, strict=True))
    assert records == [
        CallRecord(
            provider="openai",
            operation="stream",
            model="test",
            outcome="completed",
            duration=8.0,
            time_to_first_output=4.0,
            retries=2,
            retry_delay=0.75,
            usage=final_usage,
            usage_is_partial=False,
            request_id="req-success",
            status_code=201,
            error_type=None,
        )
    ]


@pytest.mark.parametrize(
    ("operation", "predicate", "expected"),
    [
        ("stream", lambda event: isinstance(event, ToolCallDelta), 2.0),
        ("stream", lambda event: False, None),
        ("chat", lambda event: True, None),
    ],
)
async def test_first_output_predicate(
    operation: str, predicate: Callable[[CallEvent], bool], expected: float | None
) -> None:
    records: list[CallRecord] = []
    now = 0.0
    middleware = ObserveMiddleware([records.append], first_output_predicate=predicate, clock=lambda: now)

    async def source() -> AsyncGenerator[CallEvent, None]:
        nonlocal now
        for event in (TextDelta("text"), ToolCallDelta("id", "tool", "{}"), Completed(object())):
            now += 1.0
            yield event

    await collect(middleware(Call("openai", operation, "test", lambda: source())))
    [record] = records
    assert record.time_to_first_output == expected


@pytest.mark.parametrize("completed", [False, True])
async def test_usage_only_stream_falls_back_to_deltas(completed: bool) -> None:
    records: list[CallRecord] = []
    middleware = ObserveMiddleware([records.append])
    delta = UsageDelta(TokenUsage(input_tokens=2))
    events = [delta, Completed(object())] if completed else [delta]
    assert await collect(middleware(Call("openai", "stream", "test", lambda: emit(*events)))) == events
    [record] = records
    assert record.outcome == "completed"
    assert record.usage == delta.usage
    assert record.usage_is_partial
    if not completed:
        assert record.time_to_first_output is None


@pytest.mark.parametrize("mode", ["closed_early", "cancelled", "failed"])
async def test_interrupted_stream_records_partial_usage_once(mode: str) -> None:
    records: list[CallRecord] = []
    middleware = ObserveMiddleware([records.append])
    entered = asyncio.Event()
    failure = StreamIncompleteError("truncated", headers={"X-Request-ID": "req-truncated"})
    first = UsageDelta(TokenUsage(input_tokens=10, cached_tokens=4, cache_write_tokens=1))
    second = UsageDelta(TokenUsage(input_tokens=-2, output_tokens=6, reasoning_tokens=2, cache_write_tokens=1))

    async def source() -> AsyncGenerator[CallEvent, None]:
        yield first
        yield second
        if mode == "failed":
            raise failure
        entered.set()
        await asyncio.Event().wait()

    async with (
        aclosing(source()) as original,
        aclosing(middleware(Call("test", "stream", "m", lambda: original))) as events,
    ):
        assert await anext(events) is first
        assert await anext(events) is second
        assert middleware.in_flight == 1
        if mode == "cancelled":
            task = asyncio.create_task(anext(events))
            await entered.wait()
            task.cancel("consumer cancelled")
            with pytest.raises(asyncio.CancelledError, match="consumer cancelled"):
                await task
        elif mode == "failed":
            with pytest.raises(StreamIncompleteError) as caught:
                await anext(events)
            assert caught.value is failure
    [record] = records
    assert record.outcome == mode
    assert record.usage == TokenUsage(
        input_tokens=8, output_tokens=6, cached_tokens=4, cache_write_tokens=2, reasoning_tokens=2
    )
    assert record.usage_is_partial
    assert record.time_to_first_output is None
    assert (
        record.error_type
        == {"failed": "StreamIncompleteError", "cancelled": "CancelledError", "closed_early": None}[mode]
    )
    assert record.request_id == ("req-truncated" if mode == "failed" else None)
    assert middleware.in_flight == 0


@pytest.mark.parametrize("mode", ["closed_early", "failed"])
async def test_public_stream_closes_or_reports_truncation(mode: str) -> None:
    records: list[CallRecord] = []
    middleware = ObserveMiddleware([records.append])
    response = sse([
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
        {"choices": [{"delta": {"content": "ok"}}]},
    ])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: response)) as client:
        model = republic.get_model("openai:test", http_client=client, api_format="chat", middlewares=[middleware])
        expectation = pytest.raises(StreamIncompleteError) if mode == "failed" else nullcontext()
        with expectation:
            async with model.stream("Hi") as stream:
                async for event in stream:
                    if mode == "closed_early":
                        assert isinstance(event, UsageDelta)
                        break
    [record] = records
    assert record.outcome == mode
    assert record.usage_is_partial
    assert record.usage == TokenUsage(input_tokens=3, output_tokens=2)
    assert middleware.in_flight == 0


async def test_logging_observer_only_logs_metadata(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("test.republic.observe")
    observer = LoggingObserver(logger, level=logging.DEBUG, retry_level=logging.INFO, error_level=logging.ERROR)
    records: list[CallRecord] = []
    middleware = ObserveMiddleware([observer, records.append])
    caplog.set_level(logging.DEBUG, logger=logger.name)
    responses = iter([
        httpx2.Response(503, text="secret retry body", headers={"Retry-After": "0", "X-Request-ID": "req-retry"}),
        httpx2.Response(
            200,
            headers={"X-Request-ID": "req-ok", "X-Test": "secret response header"},
            json={
                "choices": [
                    {
                        "message": {
                            "content": "secret response text",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "inspect", "arguments": '{"key": "secret tool argument"}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        ),
        httpx2.Response(401, text="secret error body", headers={"X-Request-ID": "req-error"}),
    ])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: next(responses))) as client:
        model = republic.get_model("openai:test", http_client=client, api_format="chat", middlewares=[middleware])
        response = await model.chat("secret prompt")
        assert response.text == "secret response text"
        assert "secret tool argument" in str(response.tool_calls[0])
        with pytest.raises(APIStatusError, match="secret error body"):
            await model.chat("secret prompt")
    assert [(record.outcome, record.request_id, record.status_code) for record in records] == [
        ("completed", "req-ok", None),
        ("failed", "req-error", 401),
    ]
    retry, success, failed = caplog.records
    assert [retry.levelno, success.levelno, failed.levelno] == [logging.INFO, logging.DEBUG, logging.ERROR]
    for log, metadata in (
        (retry, {"attempt": 1, "request_id": "req-retry", "status_code": 503}),
        (
            success,
            {
                "provider": "openai",
                "operation": "chat",
                "model": "test",
                "outcome": "completed",
                "input_tokens": 7,
                "output_tokens": 3,
                "retries": 1,
            },
        ),
        (failed, {"error_type": "APIStatusError", "status_code": 401, "request_id": "req-error"}),
    ):
        assert {key: vars(log)[key] for key in metadata} == metadata
    assert all(record.exc_info is None and "secret" not in str(vars(record)) for record in caplog.records)


@pytest.mark.parametrize("module", ["opentelemetry.trace", "opentelemetry.metrics"])
async def test_optional_otel_import(
    module: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    original = importlib.import_module

    def without_otel(name: str, package: str | None = None):
        if name == module:
            raise ModuleNotFoundError(name)
        return original(name, package)

    monkeypatch.setattr(importlib, "import_module", without_otel)
    with pytest.raises(ImportError, match=r"OTelObserver.*republic\[otel\]"):
        OTelObserver()


async def test_observe_imports_and_logs_without_otel(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("opentelemetry", "opentelemetry.trace", "opentelemetry.metrics"):
        monkeypatch.setitem(sys.modules, name, None)
    assert observe.__file__ is not None
    exports = runpy.run_path(observe.__file__)
    caplog.set_level(logging.INFO, logger="republic.middlewares")
    middleware = exports["ObserveMiddleware"]()
    event = Completed(object())
    assert await collect(middleware(Call("test", "list_models", None, lambda: emit(event)))) == [event]
    [log] = caplog.records
    assert log.name == "republic.middlewares"
    assert vars(log)["outcome"] == "completed"


class RecordingObserver:
    def __init__(self) -> None:
        self.started: list[tuple[CallInfo, list[Retry]]] = []
        self.finished: list[tuple[CallRecord, list[Retry]]] = []

    def on_start(self, info: CallInfo) -> list[Retry]:
        context: list[Retry] = []
        self.started.append((info, context))
        return context

    def on_retry(self, info: CallInfo, event: Retry, context: list[Retry]) -> None:
        context.append(event)

    def on_finish(self, record: CallRecord, context: list[Retry]) -> None:
        self.finished.append((record, context))


async def test_observer_failures_do_not_change_call(caplog: pytest.LogCaptureFixture) -> None:
    class BrokenStart(RecordingObserver):
        def on_start(self, info: CallInfo) -> list[Retry]:
            raise RuntimeError("secret start data")

    class BrokenRetryAndFinish(RecordingObserver):
        def on_retry(self, info: CallInfo, event: Retry, context: list[Retry]) -> None:
            raise asyncio.CancelledError("secret retry data")

        def on_finish(self, record: CallRecord, context: list[Retry]) -> None:
            raise ValueError("secret finish data")

    observer = RecordingObserver()
    records: list[CallRecord] = []
    middleware = ObserveMiddleware([BrokenStart(), BrokenRetryAndFinish(), observer, records.append])
    retry = Retry(APIStatusError(429, "raw error"), 1, 0.25)
    error = APIStatusError(401, "raw error", headers={"X-Request-ID": "req-failure"})
    async with aclosing(middleware(Call("test", "chat", "m", lambda: emit(retry, error=error)))) as events:
        assert await anext(events) is retry
        with pytest.raises(APIStatusError) as caught:
            await anext(events)
        assert caught.value is error
    [record] = records
    [(info, context)] = observer.started
    assert info == CallInfo("test", "chat", "m")
    assert observer.finished == [(record, [retry])]
    assert observer.finished[0][1] is context
    assert (record.outcome, record.status_code, record.request_id, record.error_type) == (
        "failed",
        401,
        "req-failure",
        "APIStatusError",
    )
    assert middleware.in_flight == 0
    assert [log.getMessage() for log in caplog.records if log.name == "republic.middlewares.observe"] == [
        "Republic observer on_start raised RuntimeError",
        "Republic observer on_retry raised CancelledError",
        "Republic observer on_finish raised ValueError",
    ]


async def test_operations_filter_is_transparent() -> None:
    observer = RecordingObserver()
    middleware = ObserveMiddleware([observer], operations={"chat"})
    error = RuntimeError("bypassed")
    event = Retry(error, 1, 0.0)
    async with aclosing(middleware(Call("test", "stream", "m", lambda: emit(event, error=error)))) as events:
        assert await anext(events) is event
        assert middleware.in_flight == 0
        with pytest.raises(RuntimeError) as caught:
            await anext(events)
        assert caught.value is error
    assert not observer.started and not observer.finished
    await collect(middleware(Call("test", "chat", "m", lambda: emit(Completed(object())))))
    assert len(observer.started) == len(observer.finished) == 1


def read_metrics(reader: InMemoryMetricReader) -> dict[str, Metric]:
    data = reader.get_metrics_data()
    assert data is not None
    return {
        metric.name: metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }


async def test_otel_spans_metrics_and_overlapping_calls() -> None:
    traces = TracerProvider()
    exporter = InMemorySpanExporter()
    traces.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader])
    observer = RecordingObserver()
    middleware = ObserveMiddleware([
        observer,
        OTelObserver(
            tracer_provider=traces, meter_provider=meter, tracer_name="observe-test", meter_name="observe-test"
        ),
    ])
    entered, release = asyncio.Event(), asyncio.Event()
    http_error = APIStatusError(503, "secret error body", headers={"X-Request-ID": "req-otel-fail"})
    retry_one = Retry(http_error, 1, 0.25)
    retry_two = Retry(http_error, 1, 0.5)

    async def stream() -> AsyncGenerator[CallEvent, None]:
        yield retry_one
        entered.set()
        await release.wait()
        yield TextDelta("secret streamed text")
        yield Completed(SimpleNamespace(usage=TokenUsage(8, 7, 2, 3, 1), request_id="req-otel-ok"))

    async def failing_call() -> AsyncGenerator[CallEvent, None]:
        assert middleware.in_flight == 2
        metric = read_metrics(reader)["republic.client.in_flight"]
        assert isinstance(metric.data, Sum)
        assert sum(point.value for point in metric.data.data_points) == 2
        yield retry_two
        raise http_error

    try:
        task = asyncio.create_task(collect(middleware(Call("openai", "stream", "test-model", lambda: stream()))))
        await entered.wait()
        try:
            assert middleware.in_flight == 1
            with pytest.raises(APIStatusError) as caught:
                await collect(middleware(Call("openai", "list_models", None, lambda: failing_call())))
            assert caught.value is http_error
            assert middleware.in_flight == 1
        finally:
            release.set()
            await task
        assert middleware.in_flight == 0

        [(stream_info, stream_context), (list_info, list_context)] = observer.started
        [(failed, finished_list_context), (completed, finished_stream_context)] = observer.finished
        assert stream_info.operation == completed.operation and list_info.operation == failed.operation
        assert stream_context is finished_stream_context and list_context is finished_list_context
        assert stream_context == [retry_one] and list_context == [retry_two]

        failed_span, streamed_span = exporter.get_finished_spans()
        assert failed_span.name == "list_models" and streamed_span.name == "stream test-model"
        assert all(span.kind == SpanKind.CLIENT for span in (failed_span, streamed_span))
        assert streamed_span.instrumentation_scope and streamed_span.instrumentation_scope.name == "observe-test"
        assert streamed_span.attributes == {
            "gen_ai.provider.name": "openai",
            "gen_ai.operation.name": "stream",
            "gen_ai.request.model": "test-model",
            "gen_ai.usage.input_tokens": 8,
            "gen_ai.usage.output_tokens": 7,
            "republic.call.outcome": "completed",
        }
        assert failed_span.status.status_code == StatusCode.ERROR and failed_span.status.description is None
        assert failed_span.attributes == {
            "gen_ai.provider.name": "openai",
            "gen_ai.operation.name": "list_models",
            "republic.call.outcome": "failed",
            "error.type": "APIStatusError",
        }
        for span, event in [(streamed_span, retry_one), (failed_span, retry_two)]:
            [span_event] = span.events
            assert span_event.name == "retry"
            assert span_event.attributes == {
                "republic.retry.attempt": 1,
                "republic.retry.delay": event.delay,
                "error.type": "APIStatusError",
            }

        metrics = read_metrics(reader)
        assert {name: metric.unit for name, metric in metrics.items()} == {
            "gen_ai.client.operation.duration": "s",
            "gen_ai.server.time_to_first_token": "s",
            "gen_ai.client.token.usage": "{token}",
            "republic.client.retries": "{retry}",
            "republic.client.in_flight": "{call}",
        }
        duration = metrics["gen_ai.client.operation.duration"].data
        ttft = metrics["gen_ai.server.time_to_first_token"].data
        tokens = metrics["gen_ai.client.token.usage"].data
        retries = metrics["republic.client.retries"].data
        in_flight = metrics["republic.client.in_flight"].data
        assert isinstance(duration, Histogram) and isinstance(ttft, Histogram)
        assert isinstance(tokens, Sum) and isinstance(retries, Sum) and isinstance(in_flight, Sum)
        assert tokens.is_monotonic and retries.is_monotonic and not in_flight.is_monotonic
        assert {point.attributes["republic.call.outcome"]: point.sum for point in duration.data_points} == {
            "failed": failed.duration,
            "completed": completed.duration,
        }
        [ttft_point] = ttft.data_points
        assert ttft_point.sum == completed.time_to_first_output
        assert ttft_point.attributes["gen_ai.operation.name"] == "stream"
        assert {point.attributes["gen_ai.token.type"]: point.value for point in tokens.data_points} == {
            "input": 8,
            "output": 7,
            "cache_read": 3,
            "cache_creation": 1,
            "reasoning": 2,
        }
        assert len(retries.data_points) == 2 and all(point.value == 1 for point in retries.data_points)
        assert len(in_flight.data_points) == 2 and all(point.value == 0 for point in in_flight.data_points)
        allowed = {
            "gen_ai.provider.name",
            "gen_ai.operation.name",
            "gen_ai.request.model",
            "republic.call.outcome",
            "error.type",
        }
        for metric in metrics.values():
            for point in metric.data.data_points:
                assert set(point.attributes) <= (allowed | {"gen_ai.token.type"})
                assert not any("req-otel" in str(value) for value in point.attributes.values())
    finally:
        meter.shutdown()
        traces.shutdown()

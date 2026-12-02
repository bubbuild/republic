"""Metadata-only logging and OpenTelemetry tracing/metrics middlewares for Republic calls."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Callable, Collection, Generator
from contextlib import aclosing, contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from republic._response import TokenUsage
from republic.events import CallEvent, Completed, Retry, UsageDelta
from republic.middlewares._common import applies_to, is_output_event, normalize_operations, require_extra

if TYPE_CHECKING:
    from opentelemetry.metrics import Meter, MeterProvider
    from opentelemetry.trace import Span, SpanKind, Status, Tracer, TracerProvider

    from republic.providers import Call

__all__ = ["LoggingMiddleware", "OTelMiddleware"]

_CallOutcome = Literal["completed", "failed", "cancelled", "closed_early"]
_ContextT = TypeVar("_ContextT")
_MetadataT = TypeVar("_MetadataT")


@dataclass(frozen=True)
class _CallSummary:
    provider: str
    operation: str
    model: str | None
    outcome: _CallOutcome
    duration: float
    time_to_first_output: float | None
    retries: int
    retry_delay: float
    usage: TokenUsage | None
    usage_is_partial: bool
    request_id: str | None
    status_code: int | None
    error_type: str | None


def _read_metadata(source: object, name: str, kind: type[_MetadataT]) -> _MetadataT | None:
    # Completion payloads and exceptions may be supplied by custom providers or middleware.
    with suppress(Exception):
        value = getattr(source, name, None)
        if isinstance(value, kind):
            return value
    return None


@contextmanager
def _isolate(hook: str) -> Generator[None]:
    try:
        yield
    except BaseException as error:
        # Telemetry hooks are synchronous: failures here belong to telemetry, never the call.
        with suppress(BaseException):
            logging.getLogger(__name__).warning("Republic telemetry %s raised %s", hook, type(error).__name__)


@dataclass
class _CallTracker:
    provider: str
    operation: str
    model: str | None
    started_at: float
    time_to_first_output: float | None = None
    retries: int = 0
    retry_delay: float = 0.0
    partial_usage: TokenUsage | None = None
    final_usage: TokenUsage | None = None
    request_id: str | None = None
    status_code: int | None = None

    def add_event(self, event: CallEvent, first_output_predicate: Callable[[CallEvent], bool]) -> None:
        if isinstance(event, UsageDelta):
            previous = self.partial_usage
            delta = event.usage
            self.partial_usage = (
                delta
                if previous is None
                else TokenUsage(
                    input_tokens=previous.input_tokens + delta.input_tokens,
                    output_tokens=previous.output_tokens + delta.output_tokens,
                    cached_tokens=previous.cached_tokens + delta.cached_tokens,
                    cache_write_tokens=previous.cache_write_tokens + delta.cache_write_tokens,
                    reasoning_tokens=previous.reasoning_tokens + delta.reasoning_tokens,
                )
            )
        elif isinstance(event, Completed):
            response = event.response
            self.final_usage = _read_metadata(response, "usage", TokenUsage) or _read_metadata(
                response, "token_usage", TokenUsage
            )
            self.request_id = _read_metadata(response, "request_id", str)
            self.status_code = _read_metadata(response, "status_code", int)
        elif isinstance(event, Retry):
            self.retries += 1
            self.retry_delay += event.delay

        if self.operation == "stream" and self.time_to_first_output is None:
            with _isolate("first_output_predicate"):
                if first_output_predicate(event):
                    self.time_to_first_output = time.monotonic() - self.started_at

    def finish(self, ended_at: float, outcome: _CallOutcome, error: BaseException | None) -> _CallSummary:
        return _CallSummary(
            provider=self.provider,
            operation=self.operation,
            model=self.model,
            outcome=outcome,
            duration=ended_at - self.started_at,
            time_to_first_output=self.time_to_first_output,
            retries=self.retries,
            retry_delay=self.retry_delay,
            usage=self.final_usage if self.final_usage is not None else self.partial_usage,
            usage_is_partial=self.final_usage is None and self.partial_usage is not None,
            request_id=_read_metadata(error, "request_id", str) or self.request_id,
            status_code=_read_metadata(error, "status_code", int) or self.status_code,
            error_type=type(error).__name__ if error is not None else None,
        )


async def _observe_call(
    call: Call,
    *,
    operations: frozenset[str] | None,
    first_output_predicate: Callable[[CallEvent], bool],
    on_start: Callable[[Call], _ContextT],
    on_retry: Callable[[Call, Retry, _ContextT], None],
    on_finish: Callable[[_CallSummary, _ContextT], None],
) -> AsyncGenerator[CallEvent, None]:
    if not applies_to(operations, call):
        async with aclosing(call.stream()) as events:
            async for event in events:
                yield event
        return

    tracker = _CallTracker(call.provider, call.operation, call.model, time.monotonic())
    outcome: _CallOutcome = "completed"
    error: BaseException | None = None
    started = False
    context: Any = None
    with _isolate("on_start"):
        context = on_start(call)
        started = True
    try:
        async with aclosing(call.stream()) as events:
            async for event in events:
                tracker.add_event(event, first_output_predicate)
                if started and isinstance(event, Retry):
                    with _isolate("on_retry"):
                        on_retry(call, event, context)
                yield event
    except GeneratorExit:
        outcome = "closed_early"
        raise
    except BaseException as exc:
        outcome = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
        error = exc
        raise
    finally:
        if started:
            summary = tracker.finish(time.monotonic(), outcome, error)
            with _isolate("on_finish"):
                on_finish(summary, context)


class LoggingMiddleware:
    """Log retry and terminal call metadata as structured stdlib log record fields."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        *,
        level: int = logging.INFO,
        retry_level: int = logging.INFO,
        error_level: int = logging.WARNING,
        first_output_predicate: Callable[[CallEvent], bool] | None = None,
        operations: Collection[str] | None = None,
    ) -> None:
        self.logger = logger if logger is not None else logging.getLogger("republic.middlewares")
        self.level = level
        self.retry_level = retry_level
        self.error_level = error_level
        self.first_output_predicate = is_output_event if first_output_predicate is None else first_output_predicate
        self.operations = normalize_operations(operations)

    def _on_start(self, call: Call) -> None:
        return None

    def _on_retry(self, call: Call, event: Retry, _context: None) -> None:
        self.logger.log(
            self.retry_level,
            "Republic call retrying",
            extra={
                "provider": call.provider,
                "operation": call.operation,
                "model": call.model,
                "attempt": event.attempt,
                "retry_delay": event.delay,
                "request_id": _read_metadata(event.error, "request_id", str),
                "status_code": _read_metadata(event.error, "status_code", int),
                "error_type": type(event.error).__name__,
            },
        )

    def _on_finish(self, summary: _CallSummary, _context: None) -> None:
        usage = summary.usage
        self.logger.log(
            self.error_level if summary.outcome == "failed" else self.level,
            "Republic call finished",
            extra={
                "provider": summary.provider,
                "operation": summary.operation,
                "model": summary.model,
                "outcome": summary.outcome,
                "duration": summary.duration,
                "time_to_first_output": summary.time_to_first_output,
                "retries": summary.retries,
                "retry_delay": summary.retry_delay,
                "input_tokens": usage.input_tokens if usage is not None else None,
                "output_tokens": usage.output_tokens if usage is not None else None,
                "cached_tokens": usage.cached_tokens if usage is not None else None,
                "cache_write_tokens": usage.cache_write_tokens if usage is not None else None,
                "reasoning_tokens": usage.reasoning_tokens if usage is not None else None,
                "usage_is_partial": summary.usage_is_partial,
                "request_id": summary.request_id,
                "status_code": summary.status_code,
                "error_type": summary.error_type,
            },
        )

    def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        return _observe_call(
            call,
            operations=self.operations,
            first_output_predicate=self.first_output_predicate,
            on_start=self._on_start,
            on_retry=self._on_retry,
            on_finish=self._on_finish,
        )


def _otel_attributes(provider: str, operation: str, model: str | None) -> dict[str, str]:
    attrs = {"gen_ai.provider.name": provider, "gen_ai.operation.name": operation}
    if model is not None:
        attrs["gen_ai.request.model"] = model
    return attrs


class OTelMiddleware:
    """Emit GenAI spans and metrics for Republic calls using the optional OpenTelemetry API."""

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        tracer_name: str = "republic",
        meter_name: str = "republic",
        first_output_predicate: Callable[[CallEvent], bool] | None = None,
        operations: Collection[str] | None = None,
    ) -> None:
        self.operations = normalize_operations(operations)
        self.first_output_predicate = is_output_event if first_output_predicate is None else first_output_predicate
        trace = require_extra("opentelemetry.trace", "otel", feature="OTelMiddleware")
        metrics = require_extra("opentelemetry.metrics", "otel", feature="OTelMiddleware")
        self._tracer: Tracer = trace.get_tracer(tracer_name, tracer_provider=tracer_provider)
        self._client_span_kind: SpanKind = trace.SpanKind.CLIENT
        self._error_status: Status = trace.Status(trace.StatusCode.ERROR)
        meter: Meter = metrics.get_meter(meter_name, meter_provider=meter_provider)
        self._duration = meter.create_histogram("gen_ai.client.operation.duration", unit="s")
        self._ttft = meter.create_histogram("gen_ai.server.time_to_first_token", unit="s")
        self._tokens = meter.create_counter("gen_ai.client.token.usage", unit="{token}")
        self._retries = meter.create_counter("republic.client.retries", unit="{retry}")
        self._in_flight = meter.create_up_down_counter("republic.client.in_flight", unit="{call}")

    def _on_start(self, call: Call) -> Span:
        attrs = _otel_attributes(call.provider, call.operation, call.model)
        name = f"{call.operation} {call.model}" if call.model else call.operation
        span = self._tracer.start_span(name, kind=self._client_span_kind, attributes=attrs)
        try:
            self._in_flight.add(1, attrs)
        except BaseException:
            span.end()
            raise
        return span

    def _on_retry(self, _call: Call, event: Retry, span: Span) -> None:
        span.add_event(
            "retry",
            {
                "republic.retry.attempt": event.attempt,
                "republic.retry.delay": event.delay,
                "error.type": type(event.error).__name__,
            },
        )

    def _on_finish(self, summary: _CallSummary, span: Span) -> None:
        try:
            attrs = _otel_attributes(summary.provider, summary.operation, summary.model)
            self._in_flight.add(-1, attrs)
            attrs = {**attrs, "republic.call.outcome": summary.outcome}
            if summary.error_type is not None:
                attrs["error.type"] = summary.error_type
                span.set_attribute("error.type", summary.error_type)
            span.set_attribute("republic.call.outcome", summary.outcome)
            if summary.outcome == "failed":
                span.set_status(self._error_status)
            if summary.usage is not None:
                self._record_tokens(summary.usage, span, attrs)
            self._duration.record(summary.duration, attrs)
            if summary.time_to_first_output is not None:
                self._ttft.record(summary.time_to_first_output, attrs)
            if summary.retries:
                self._retries.add(summary.retries, attrs)
        finally:
            span.end()

    def _record_tokens(self, usage: TokenUsage, span: Span, attrs: dict[str, str]) -> None:
        span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
        for kind, count in (
            ("input", usage.input_tokens),
            ("output", usage.output_tokens),
            ("cache_read", usage.cached_tokens),
            ("cache_creation", usage.cache_write_tokens),
            ("reasoning", usage.reasoning_tokens),
        ):
            if count > 0:
                self._tokens.add(count, {**attrs, "gen_ai.token.type": kind})

    def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        return _observe_call(
            call,
            operations=self.operations,
            first_output_predicate=self.first_output_predicate,
            on_start=self._on_start,
            on_retry=self._on_retry,
            on_finish=self._on_finish,
        )

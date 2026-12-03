"""Metadata-only logging, tracing, and metrics for logical Republic calls."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Callable, Collection, Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, runtime_checkable

from republic._response import TokenUsage
from republic.events import CallEvent, Completed, Retry, UsageDelta
from republic.middlewares._common import applies_to, is_output_event, normalize_operations, require_extra

if TYPE_CHECKING:
    from opentelemetry.metrics import Meter, MeterProvider
    from opentelemetry.trace import Span, SpanKind, Status, Tracer, TracerProvider

    from republic.providers import Call

__all__ = ["CallInfo", "CallOutcome", "CallRecord", "LoggingObserver", "OTelObserver", "ObserveMiddleware", "Observer"]

CallOutcome = Literal["completed", "failed", "cancelled", "closed_early"]
_MetadataT = TypeVar("_MetadataT")


@dataclass(frozen=True)
class CallInfo:
    """Metadata available before a logical call runs."""

    provider: str
    operation: str
    model: str | None


@dataclass(frozen=True)
class CallRecord:
    """Terminal call metadata, with durations in seconds and no message content."""

    provider: str
    operation: str
    model: str | None
    outcome: CallOutcome
    duration: float
    time_to_first_output: float | None
    retries: int
    retry_delay: float
    usage: TokenUsage | None
    usage_is_partial: bool
    request_id: str | None
    status_code: int | None
    error_type: str | None


@runtime_checkable
class Observer(Protocol):
    """Synchronous hooks sharing the context returned by a successful start."""

    def on_start(self, info: CallInfo) -> Any: ...

    def on_retry(self, info: CallInfo, event: Retry, context: Any) -> None: ...

    def on_finish(self, record: CallRecord, context: Any) -> None: ...


def _read_metadata(source: object, name: str, kind: type[_MetadataT]) -> _MetadataT | None:
    # Completion payloads and exceptions may be supplied by custom providers or middleware.
    with suppress(Exception):
        value = getattr(source, name, None)
        if isinstance(value, kind):
            return value
    return None


class LoggingObserver:
    """Log retry and terminal metadata as structured stdlib log record fields."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        *,
        level: int = logging.INFO,
        retry_level: int = logging.INFO,
        error_level: int = logging.WARNING,
    ) -> None:
        self.logger = logger if logger is not None else logging.getLogger("republic.middlewares")
        self.level = level
        self.retry_level = retry_level
        self.error_level = error_level

    def on_start(self, info: CallInfo) -> None:
        pass

    def on_retry(self, info: CallInfo, event: Retry, context: Any) -> None:
        self.logger.log(
            self.retry_level,
            "Republic call retrying",
            extra={
                "provider": info.provider,
                "operation": info.operation,
                "model": info.model,
                "attempt": event.attempt,
                "retry_delay": event.delay,
                "request_id": _read_metadata(event.error, "request_id", str),
                "status_code": _read_metadata(event.error, "status_code", int),
                "error_type": type(event.error).__name__,
            },
        )

    def on_finish(self, record: CallRecord, context: Any) -> None:
        usage = record.usage
        self.logger.log(
            self.error_level if record.outcome == "failed" else self.level,
            "Republic call finished",
            extra={
                "provider": record.provider,
                "operation": record.operation,
                "model": record.model,
                "outcome": record.outcome,
                "duration": record.duration,
                "time_to_first_output": record.time_to_first_output,
                "retries": record.retries,
                "retry_delay": record.retry_delay,
                "input_tokens": usage.input_tokens if usage is not None else None,
                "output_tokens": usage.output_tokens if usage is not None else None,
                "cached_tokens": usage.cached_tokens if usage is not None else None,
                "cache_write_tokens": usage.cache_write_tokens if usage is not None else None,
                "reasoning_tokens": usage.reasoning_tokens if usage is not None else None,
                "usage_is_partial": record.usage_is_partial,
                "request_id": record.request_id,
                "status_code": record.status_code,
                "error_type": record.error_type,
            },
        )


def _otel_attributes(call: CallInfo | CallRecord) -> dict[str, str]:
    attrs = {"gen_ai.provider.name": call.provider, "gen_ai.operation.name": call.operation}
    if call.model is not None:
        attrs["gen_ai.request.model"] = call.model
    return attrs


class OTelObserver:
    """Emit GenAI spans and metrics using the optional OpenTelemetry API."""

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        tracer_name: str = "republic",
        meter_name: str = "republic",
    ) -> None:
        trace = require_extra("opentelemetry.trace", "otel", feature="OTelObserver")
        metrics = require_extra("opentelemetry.metrics", "otel", feature="OTelObserver")
        self._tracer: Tracer = trace.get_tracer(tracer_name, tracer_provider=tracer_provider)
        self._client_span_kind: SpanKind = trace.SpanKind.CLIENT
        self._error_status: Status = trace.Status(trace.StatusCode.ERROR)
        meter: Meter = metrics.get_meter(meter_name, meter_provider=meter_provider)
        self._duration = meter.create_histogram("gen_ai.client.operation.duration", unit="s")
        self._ttft = meter.create_histogram("gen_ai.server.time_to_first_token", unit="s")
        self._tokens = meter.create_counter("gen_ai.client.token.usage", unit="{token}")
        self._retries = meter.create_counter("republic.client.retries", unit="{retry}")
        self._in_flight = meter.create_up_down_counter("republic.client.in_flight", unit="{call}")

    def on_start(self, info: CallInfo) -> Span:
        attrs = _otel_attributes(info)
        name = f"{info.operation} {info.model}" if info.model else info.operation
        span = self._tracer.start_span(name, kind=self._client_span_kind, attributes=attrs)
        try:
            self._in_flight.add(1, attrs)
        except BaseException:
            span.end()
            raise
        return span

    def on_retry(self, info: CallInfo, event: Retry, context: Span) -> None:
        context.add_event(
            "retry",
            {
                "republic.retry.attempt": event.attempt,
                "republic.retry.delay": event.delay,
                "error.type": type(event.error).__name__,
            },
        )

    def on_finish(self, record: CallRecord, context: Span) -> None:
        try:
            attrs = _otel_attributes(record)
            self._in_flight.add(-1, attrs)
            attrs = {**attrs, "republic.call.outcome": record.outcome}
            if record.error_type is not None:
                attrs["error.type"] = record.error_type
                context.set_attribute("error.type", record.error_type)
            context.set_attribute("republic.call.outcome", record.outcome)
            if record.outcome == "failed":
                context.set_status(self._error_status)
            if record.usage is not None:
                self._record_tokens(record.usage, context, attrs)
            self._duration.record(record.duration, attrs)
            if record.time_to_first_output is not None:
                self._ttft.record(record.time_to_first_output, attrs)
            if record.retries:
                self._retries.add(record.retries, attrs)
        finally:
            context.end()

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


@dataclass(frozen=True)
class _CallbackObserver:
    callback: Callable[[CallRecord], None]

    def on_start(self, info: CallInfo) -> None:
        pass

    def on_retry(self, info: CallInfo, event: Retry, context: Any) -> None:
        pass

    def on_finish(self, record: CallRecord, context: Any) -> None:
        self.callback(record)


@contextmanager
def _isolate_observer(hook: str) -> Generator[None]:
    try:
        yield
    except BaseException as error:
        # Hooks are synchronous: even a cancellation raised here belongs to the hook, not the call.
        with suppress(BaseException):
            logging.getLogger(__name__).warning("Republic observer %s raised %s", hook, type(error).__name__)


@dataclass
class _CallState:
    info: CallInfo
    started_at: float
    time_to_first_output: float | None = None
    retries: int = 0
    retry_delay: float = 0.0
    partial_usage: TokenUsage | None = None
    final_usage: TokenUsage | None = None
    request_id: str | None = None
    status_code: int | None = None

    def add_event(self, event: CallEvent) -> None:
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

    def record(self, ended_at: float, outcome: CallOutcome, error: BaseException | None) -> CallRecord:
        return CallRecord(
            provider=self.info.provider,
            operation=self.info.operation,
            model=self.info.model,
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


class ObserveMiddleware:
    """Observe logical calls without changing their events, responses, or errors."""

    def __init__(
        self,
        observers: Sequence[Observer | Callable[[CallRecord], None]] | None = None,
        *,
        first_output_predicate: Callable[[CallEvent], bool] | None = None,
        operations: Collection[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.operations = normalize_operations(operations)
        if observers is None:
            observers = (LoggingObserver(),)
        self._observers = tuple(
            observer if isinstance(observer, Observer) else _CallbackObserver(observer) for observer in observers
        )
        self._first_output_predicate = is_output_event if first_output_predicate is None else first_output_predicate
        self._clock = clock
        self._in_flight = 0

    @property
    def in_flight(self) -> int:
        """Number of matching calls currently running."""
        return self._in_flight

    def _start_observers(self, info: CallInfo) -> list[tuple[Observer, Any]]:
        active = []
        for observer in self._observers:
            with _isolate_observer("on_start"):
                active.append((observer, observer.on_start(info)))
        return active

    def _observe_event(self, state: _CallState, event: CallEvent, active: list[tuple[Observer, Any]]) -> None:
        state.add_event(event)
        if state.info.operation == "stream" and state.time_to_first_output is None:
            with _isolate_observer("first_output_predicate"):
                if self._first_output_predicate(event):
                    state.time_to_first_output = self._clock() - state.started_at
        if isinstance(event, Retry):
            for observer, context in active:
                with _isolate_observer("on_retry"):
                    observer.on_retry(state.info, event, context)

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self.operations, call):
            async for event in call.stream():
                yield event
            return

        state = _CallState(CallInfo(call.provider, call.operation, call.model), self._clock())
        outcome: CallOutcome = "completed"
        error: BaseException | None = None
        self._in_flight += 1
        active = self._start_observers(state.info)
        try:
            async for event in call.stream():
                self._observe_event(state, event, active)
                yield event
        except GeneratorExit:
            outcome = "closed_early"
            raise
        except BaseException as exc:
            outcome = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            error = exc
            raise
        finally:
            self._in_flight -= 1
            record = state.record(self._clock(), outcome, error)
            for observer, context in active:
                with _isolate_observer("on_finish"):
                    observer.on_finish(record, context)

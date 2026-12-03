"""Record Republic calls as JSON Lines and replay them without a provider request."""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Callable, Collection, Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal, NoReturn

from republic._content import Image, Message, _part_from_dict, _part_to_dict, _tool_call_from_dict, _tool_call_to_dict
from republic._response import (
    BuiltinToolCall,
    Citation,
    EmbeddingResponse,
    ImageResponse,
    ModelInfo,
    Response,
    TokenUsage,
)
from republic.decisions import ChoiceAnswer, DecisionResponse, NoulAnswer, ScoreAnswer
from republic.errors import (
    APIConnectionError,
    APIResponseError,
    APIStatusError,
    APITimeoutError,
    StreamIncompleteError,
    request_id,
)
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
from republic.middlewares._common import ReplayError, applies_to, normalize_operations
from republic.providers import Call

__all__ = ["DEFAULT_SCRUBBED_HEADERS", "RecordReplayMiddleware", "RecordReplayMode"]

RecordReplayMode = Literal["auto", "record", "replay", "rewrite"]
DEFAULT_SCRUBBED_HEADERS: frozenset[str] = frozenset({
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "cookie",
    "set-cookie",
})

_Object = dict[str, Any]
_MatchKey = tuple[str, str, str | None, str | None]

# Match the more specific subclasses first.
_API_ERRORS = (APIStatusError, APITimeoutError, APIConnectionError, StreamIncompleteError, APIResponseError)
_API_ERROR_TYPES = {cls.__name__: cls for cls in _API_ERRORS[1:]}
_DELTA_TYPES = {
    "text_delta": TextDelta,
    "reasoning_delta": ReasoningDelta,
    "refusal_delta": RefusalDelta,
    "tool_call_delta": ToolCallDelta,
}
_DELTA_TAGS = {cls: tag for tag, cls in _DELTA_TYPES.items()}
_ANSWER_TYPES = {"noul": NoulAnswer, "choice": ChoiceAnswer, "score": ScoreAnswer}


class RecordReplayMiddleware:
    """Record complete calls to a file or memory, and replay them by call identity.

    In auto mode, live calls are already consumed in the current pass. Call
    ``rewind()`` to replay them without reopening the cassette. An instance is
    intended to be shared by calls on a single event loop.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        mode: RecordReplayMode = "auto",
        key_fn: Callable[[Call], str] | None = None,
        match_order: bool = False,
        record_retries: bool = True,
        record_errors: bool = True,
        replay_timing: bool = False,
        timing_scale: float = 1.0,
        scrub_headers: Collection[str] | None = None,
        scrubber: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        operations: Collection[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if mode not in ("auto", "record", "replay", "rewrite"):
            raise ValueError(f"Unknown record/replay mode: {mode!r}")
        if not _valid_delay(timing_scale):
            raise ValueError("timing_scale must be a finite nonnegative number")
        self._path = None if path is None else Path(path)
        self._mode = mode
        self._key_fn = key_fn
        self._match_order = match_order
        self._record_retries = record_retries
        self._record_errors = record_errors
        self._replay_timing = replay_timing
        self._timing_scale = float(timing_scale)
        self._scrub_headers = (
            DEFAULT_SCRUBBED_HEADERS if scrub_headers is None else frozenset(name.lower() for name in scrub_headers)
        )
        self._scrubber = scrubber
        self._operations = normalize_operations(operations)
        self._clock = clock
        self._entries: list[_Object] = []
        self._ordered: deque[_Object] = deque()
        self._by_key: dict[_MatchKey, deque[_Object]] = defaultdict(deque)
        self._remaining = 0
        self._recorded_count = 0
        if self._path is not None and mode in ("auto", "replay"):
            self._entries = _load(self._path)
            self.rewind()

    @property
    def remaining(self) -> int:
        """The number of unconsumed replay entries in the current pass."""
        return self._remaining

    @property
    def recorded_count(self) -> int:
        """The number of calls newly recorded by this instance."""
        return self._recorded_count

    def rewind(self) -> None:
        """Make all loaded and newly recorded entries available for another pass."""
        self._ordered.clear()
        self._by_key.clear()
        if self._match_order:
            self._ordered.extend(self._entries)
        else:
            for entry in self._entries:
                self._by_key[_entry_key(entry)].append(entry)
        self._remaining = len(self._entries)

    def assert_exhausted(self) -> None:
        """Raise if the current replay still has unconsumed entries."""
        if self.remaining:
            raise ReplayError(f"Cassette has {self.remaining} unconsumed replay entries")

    async def __call__(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        if not applies_to(self._operations, call):
            async for event in call.stream():
                yield event
            return

        key = (call.provider, call.operation, call.model, None if self._key_fn is None else self._key_fn(call))
        if (entry := self._take(key)) is not None:
            async for event in self._replay(call, entry):
                yield event
            return

        events: list[_Object] = []
        previous = self._clock()
        stream = call.stream()
        while True:
            try:
                event = await anext(stream)
            except StopAsyncIteration:
                self._store(call, key, events)
                return
            except _API_ERRORS as error:
                if self._record_errors:
                    dt = max(0.0, self._clock() - previous)
                    self._store(call, key, events, {"dt": dt, "error": self._encode_error(error)})
                raise
            if self._record_retries or not isinstance(event, Retry):
                now = self._clock()
                # The consumer and the scrubber can both mutate nested payloads.
                encoded = deepcopy(self._encode_call_event(call, event))
                events.append({"dt": max(0.0, now - previous), "event": encoded})
                previous = now
            yield event

    def _take(self, key: _MatchKey) -> _Object | None:
        if self._mode in ("record", "rewrite"):
            return None
        if self._match_order:
            queue = self._ordered
            if queue and (expected := _entry_key(queue[0])) != key:
                raise ReplayError(f"Recording order mismatch: expected {expected!r}, got {key!r}")
        else:
            queue = self._by_key.get(key)
        if not queue:
            if self._mode == "replay":
                raise ReplayError(f"No recording for call {key!r}")
            return None
        self._remaining -= 1
        return queue.popleft()

    def _store(self, call: Call, key: _MatchKey, events: list[_Object], error: _Object | None = None) -> None:
        provider, operation, model, custom_key = key
        entry = {
            "version": 1,
            "provider": provider,
            "operation": operation,
            "model": model,
            "key": custom_key,
            "events": events,
            "error": error,
        }
        if call._stream_state is not None and (headers := call._stream_state.headers) is not None:
            entry["stream_headers"] = self._headers(headers)
        if self._scrubber is not None:
            entry = self._scrubber(entry)
        # A JSON round trip keeps memory and file replay identical and snapshots mutable fields.
        try:
            line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            snapshot = json.loads(line)
            _validate_entry(snapshot)
            data = (line + "\n").encode("utf-8")
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise ReplayError(f"Cannot serialize recording for {key!r}: {exc}") from exc
        if self._path is not None:
            rewrite = self._mode == "rewrite" and self._recorded_count == 0
            _write_line(self._path, data, rewrite=rewrite)
        self._entries.append(snapshot)
        self._recorded_count += 1

    async def _replay(self, call: Call, entry: _Object) -> AsyncGenerator[CallEvent, None]:
        # Decoding can expose mutable application data; don't let replay edit the cassette.
        entry = deepcopy(entry)
        headers = _recorded_stream_headers(entry) if call._stream_state is not None else None
        for item in entry["events"]:
            try:
                await self._wait(item["dt"])
                event = _decode_event(item["event"])
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ReplayError(f"Cannot decode recording for {_entry_key(entry)!r}: {exc}") from exc
            if call._stream_state is not None and headers is not None and not isinstance(event, Retry):
                call._stream_state.headers = headers
            if call._finish_chat is not None and isinstance(event, Completed) and isinstance(event.response, Response):
                event = Completed(await call._finish_chat(event.response))
            yield event
        if (terminal := entry["error"]) is None:
            return
        try:
            await self._wait(terminal["dt"])
            error = _decode_error(terminal["error"], generic=False)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ReplayError(f"Cannot decode recording for {_entry_key(entry)!r}: {exc}") from exc
        if call._stream_state is not None and headers is not None:
            call._stream_state.headers = headers
        raise error

    async def _wait(self, dt: float) -> None:
        if self._replay_timing and (delay := dt * self._timing_scale) > 0:
            if not math.isfinite(delay):
                raise ReplayError("Scaled replay delay is not finite")
            await asyncio.sleep(delay)

    def _headers(self, headers: Mapping[str, str]) -> dict[str, str]:
        return {name: value for key, value in headers.items() if (name := key.lower()) not in self._scrub_headers}

    def _encode_error(self, error: Exception) -> _Object:
        for cls in _API_ERRORS:
            if isinstance(error, cls):
                payload = {
                    "type": cls.__name__,
                    "message": str(error),
                    "headers": self._headers(error.headers),
                    "after_response": error._after_response,
                }
                if isinstance(error, APIStatusError):
                    payload.update(status_code=error.status_code, body=error.body)
                return payload
        return {"type": "exception", "name": type(error).__name__, "message": str(error)}

    def _encode_call_event(self, call: Call, event: CallEvent) -> _Object:
        if call._finish_chat is not None and isinstance(event, Completed) and isinstance(event.response, Response):
            # Replay validates the recorded message with the current call's schema.
            event = Completed(replace(event.response, output=None))
        return self._encode_event(event)

    def _encode_event(self, event: CallEvent) -> _Object:
        match event:
            case TextDelta() | ReasoningDelta() | RefusalDelta() | ToolCallDelta():
                return {"type": _DELTA_TAGS[type(event)], **asdict(event)}
            case UsageDelta(usage):
                return {"type": "usage_delta", "usage": asdict(usage)}
            case ImageReady(image):
                return {"type": "image_ready", "image": _part_to_dict(image)}
            case ToolCallReady(call):
                return {"type": "tool_call_ready", "call": _tool_call_to_dict(call)}
            case BuiltinToolCallReady(call):
                return {"type": "builtin_tool_call_ready", "call": _encode_builtin(call)}
            case CitationAdded(citation):
                return {"type": "citation_added", "citation": asdict(citation)}
            case Retry(error, attempt, delay):
                return {"type": "retry", "error": self._encode_error(error), "attempt": attempt, "delay": delay}
            case Completed(response):
                return {"type": "completed", "response": self._encode_response(response)}
            case _:
                raise ReplayError(f"Unsupported call event: {type(event).__name__}")

    def _encode_response(self, response: Any) -> _Object:
        if isinstance(response, list) and all(isinstance(model, ModelInfo) for model in response):
            return {
                "type": "models",
                "models": [
                    {"id": model.id, "display_name": model.display_name, "raw": dict(model.raw)} for model in response
                ],
            }
        if not isinstance(response, (Response, EmbeddingResponse, ImageResponse, DecisionResponse)):
            raise ReplayError(f"Unsupported completed response: {type(response).__name__}")
        common = {
            "token_usage": asdict(response.token_usage),
            "headers": self._headers(response.headers),
        }
        common["request_id"] = request_id(common["headers"])
        if isinstance(response, Response):
            return {
                "type": "response",
                **common,
                "message": response.message.to_dict(),
                "output": _encode_output(response.output),
                "finish_reason": response.finish_reason,
                "refusal": response.refusal,
                "citations": [asdict(citation) for citation in response.citations],
                "builtin_tool_calls": [_encode_builtin(call) for call in response.builtin_tool_calls],
                "id": response.id,
                "model": response.model,
            }
        if isinstance(response, EmbeddingResponse):
            return {"type": "embedding", **common, "vectors": response.vectors, "model": response.model}
        if isinstance(response, ImageResponse):
            return {
                "type": "image",
                **common,
                "image_parts": [_part_to_dict(image) for image in response.image_parts],
                "revised_prompts": response.revised_prompts,
            }
        return {
            "type": "decision",
            **common,
            "model": response.model,
            "answers": {key: _encode_answer(answer) for key, answer in response.answers.items()},
        }


def _valid_delay(value: Any) -> bool:
    # The bounded comparison also handles integers too large to convert to float.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= sys.float_info.max


def _entry_key(entry: _Object) -> _MatchKey:
    return entry["provider"], entry["operation"], entry["model"], entry["key"]


def _recorded_stream_headers(entry: _Object) -> dict[str, str] | None:
    if "stream_headers" in entry:
        return entry["stream_headers"]
    # Earlier v1 recordings only carried headers on the completion or error.
    for item in reversed(entry["events"]):
        event = item["event"]
        if event.get("type") == "completed" and isinstance(response := event.get("response"), dict):
            return response.get("headers")
    terminal = entry["error"]
    if terminal is not None and any(item["event"].get("type") != "retry" for item in entry["events"]):
        return terminal["error"].get("headers")
    return None


def _validate_entry(entry: Any) -> None:
    if not isinstance(entry, dict):
        raise TypeError("Expected a cassette entry object")
    version = entry.get("version")
    if type(version) is not int or version != 1:
        raise ValueError(f"Unsupported recording version: {version!r}")
    provider, operation, model, key = _entry_key(entry)
    if not isinstance(provider, str) or not isinstance(operation, str):
        raise TypeError("Recording provider and operation must be strings")
    if (model is not None and not isinstance(model, str)) or (key is not None and not isinstance(key, str)):
        raise ValueError("Recording model and key must be strings or null")
    if "stream_headers" in entry:
        headers = entry["stream_headers"]
        if not isinstance(headers, dict) or any(not isinstance(value, str) for value in headers.values()):
            raise TypeError("Recording stream_headers must be an object of strings")
    events = entry["events"]
    if not isinstance(events, list):
        raise TypeError("Recording events must be a list")
    for item in events:
        _validate_item(item, "event")
    if (error := entry["error"]) is not None:
        _validate_item(error, "error")


def _validate_item(item: Any, field: str) -> None:
    if not isinstance(item, dict) or not _valid_delay(item.get("dt")) or not isinstance(item.get(field), dict):
        raise ValueError(f"Invalid timed {field} in recording")


def _reject_json_constant(value: str) -> NoReturn:
    raise ValueError(f"Invalid JSON constant: {value}")


def _load(path: Path) -> list[_Object]:
    entries = []
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return entries
    except OSError as exc:
        raise ReplayError(f"Cannot read cassette {path}: {exc}") from exc
    try:
        with stream:
            for number, line in enumerate(stream, 1):
                try:
                    text = line.decode("utf-8")
                    if not text.strip():
                        continue
                    entry = json.loads(text, parse_constant=_reject_json_constant)
                    _validate_entry(entry)
                except (KeyError, TypeError, ValueError, RecursionError) as exc:
                    raise ReplayError(f"Invalid cassette {path} at line {number}: {exc}") from exc
                entries.append(entry)
    except OSError as exc:
        raise ReplayError(f"Cannot read cassette {path}: {exc}") from exc
    return entries


def _write_line(path: Path, data: bytes, *, rewrite: bool) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb" if rewrite else "a+b") as stream:
            # An existing cassette can end with a valid JSON object but no line feed.
            if not rewrite and stream.tell():
                stream.seek(-1, 2)
                if stream.read(1) != b"\n":
                    data = b"\n" + data
            stream.write(data)
    except OSError as exc:
        raise ReplayError(f"Cannot write cassette {path}: {exc}") from exc


class _RecordedException(RuntimeError):
    """A retry failure whose original exception class is not part of Republic's API."""

    def __init__(self, name: str, message: str) -> None:
        super().__init__(message)
        self.name = name


def _decode_error(data: _Object, *, generic: bool) -> Exception:
    kind = data["type"]
    if kind == "exception" and generic:
        return _RecordedException(data["name"], data["message"])
    if kind == "APIStatusError":
        return APIStatusError(data["status_code"], data["body"], headers=data["headers"])
    if kind in _API_ERROR_TYPES:
        return _API_ERROR_TYPES[kind](
            data["message"], headers=data["headers"], after_response=data.get("after_response", False)
        )
    raise ValueError(f"Unknown recorded error type: {kind!r}")


def _encode_output(output: Any) -> Any:
    # Avoid importing Pydantic: its public JSON-mode method also handles nested models.
    dump = getattr(output, "model_dump", None)
    if callable(dump):
        try:
            output = dump(mode="json")
        except Exception as exc:
            raise ReplayError(f"Cannot serialize Response.output with model_dump: {exc}") from exc
    try:
        return json.loads(json.dumps(output, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ReplayError(f"Response.output is not JSON-serializable: {exc}") from exc


def _encode_builtin(call: BuiltinToolCall) -> _Object:
    return {"name": call.name, "input": dict(call.input), "output": call.output, "id": call.id}


def _encode_answer(answer: NoulAnswer | ChoiceAnswer | ScoreAnswer) -> _Object:
    if isinstance(answer, NoulAnswer):
        return asdict(answer)
    common = {"type": answer.type, "probabilities": dict(answer.probabilities), "confidence": answer.confidence}
    if isinstance(answer, ChoiceAnswer):
        return {**common, "choice": answer.choice}
    return {**common, "score": answer.score, "legend": dict(answer.legend)}


def _decode_image(data: _Object) -> Image:
    image = _part_from_dict(data)
    if not isinstance(image, Image):
        raise TypeError("Expected an image part")
    return image


def _decode_event(data: _Object) -> CallEvent:
    kind = data["type"]
    if kind in _DELTA_TYPES:
        return _DELTA_TYPES[kind](**{key: value for key, value in data.items() if key != "type"})
    match kind:
        case "usage_delta":
            return UsageDelta(TokenUsage(**data["usage"]))
        case "image_ready":
            return ImageReady(_decode_image(data["image"]))
        case "tool_call_ready":
            return ToolCallReady(_tool_call_from_dict(data["call"]))
        case "builtin_tool_call_ready":
            return BuiltinToolCallReady(BuiltinToolCall(**data["call"]))
        case "citation_added":
            return CitationAdded(Citation(**data["citation"]))
        case "retry":
            return Retry(_decode_error(data["error"], generic=True), data["attempt"], data["delay"])
        case "completed":
            return Completed(_decode_response(data["response"]))
        case _:
            raise ValueError(f"Unknown recorded event type: {kind!r}")


def _decode_response(data: _Object) -> Any:
    kind = data["type"]
    if kind == "models":
        return [ModelInfo(**model) for model in data["models"]]
    common: _Object = {
        "token_usage": TokenUsage(**data["token_usage"]),
        "request_id": data["request_id"],
        "headers": data["headers"],
    }
    match kind:
        case "response":
            return Response(
                Message.from_dict(data["message"]),
                **common,
                output=data["output"],
                finish_reason=data["finish_reason"],
                refusal=data["refusal"],
                citations=tuple(Citation(**citation) for citation in data["citations"]),
                builtin_tool_calls=tuple(BuiltinToolCall(**call) for call in data["builtin_tool_calls"]),
                id=data["id"],
                model=data["model"],
            )
        case "embedding":
            return EmbeddingResponse(data["vectors"], **common, model=data["model"])
        case "image":
            return ImageResponse(
                [_decode_image(image) for image in data["image_parts"]],
                **common,
                revised_prompts=data["revised_prompts"],
            )
        case "decision":
            answers = {key: _ANSWER_TYPES[answer["type"]](**answer) for key, answer in data["answers"].items()}
            return DecisionResponse(answers, **common, model=data["model"])
        case _:
            raise ValueError(f"Unknown recorded response type: {kind!r}")

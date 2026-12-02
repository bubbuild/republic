"""The base class shared by built-in and custom providers."""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import TYPE_CHECKING, Any, ClassVar, Self, TypeAlias, TypeVar

import httpx2

from republic._response import ModelInfo
from republic.auth import Auth, HeaderAuth
from republic.errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    UnsupportedApiFormatError,
    UnsupportedFeatureError,
)
from republic.events import CallEvent, Completed
from republic.formats import _API_FORMATS, ApiFormatName
from republic.formats._base import (
    ApiFormat,
    ChatApiFormat,
    ChatRequest,
    DecisionApiFormat,
    EmbeddingApiFormat,
    HttpRequest,
    ImageApiFormat,
)
from republic.formats._sse import ServerSentEvent, iter_events

if TYPE_CHECKING:
    from republic._models import ChatModel, DecisionModel, EmbeddingModel, ImageModel
    from republic.history import HistoryProtocol

DEFAULT_TIMEOUT = httpx2.Timeout(600, connect=10)

_FormatT = TypeVar("_FormatT", bound=ApiFormat)


@dataclass(frozen=True)
class Call:
    """The public call a middleware wraps."""

    provider: str
    operation: str
    """``chat``, ``stream``, ``embed``, ``generate``, ``edit``, ``decide`` or ``list_models``."""
    model: str | None
    """``None`` for ``list_models``."""
    events: AsyncGenerator[CallEvent, None] = field(compare=False, repr=False)
    """The events of the next layer in: ``Retry`` events, stream events, and a final ``Completed``.

    Errors are raised from the iteration.
    """
    _open: Callable[[], AsyncGenerator[CallEvent, None]] | None = field(default=None, compare=False, repr=False)

    def open(self) -> AsyncGenerator[CallEvent, None]:
        """Open a fresh event stream for another attempt of the next layer in."""
        if self._open is None:
            raise RuntimeError("This Call cannot be opened more than once")
        return self._open()


Middleware: TypeAlias = Callable[[Call], AsyncGenerator[CallEvent, None]]
"""An async generator function that iterates ``call.events`` and yields the events passed on."""


@dataclass(frozen=True)
class HttpStream:
    events: AsyncIterator[ServerSentEvent]
    headers: Mapping[str, str]


def _wrap_layer(
    middleware: Middleware,
    provider: str,
    operation: str,
    model: str | None,
    inner: Callable[[], AsyncGenerator[CallEvent, None]],
) -> Callable[[], AsyncGenerator[CallEvent, None]]:
    async def run() -> AsyncGenerator[CallEvent, None]:
        events = inner()
        gen = middleware(Call(provider, operation, model, events, _open=inner))
        try:
            async for event in gen:
                yield event
        finally:
            try:
                await gen.aclose()
            finally:
                await events.aclose()

    return run


class MiddlewareStack:
    """A provider's middleware stack, shared by all of its calls."""

    def __init__(self, provider: Provider, middlewares: Sequence[Middleware]) -> None:
        self.provider = provider
        self.middlewares = tuple(middlewares)

    def wrap_call(
        self,
        provider: str,
        operation: str,
        model: str | None,
        source: Callable[[], AsyncGenerator[CallEvent, None]],
    ) -> AsyncGenerator[CallEvent, None]:
        """Wrap a restartable call factory through every middleware; the first is outermost.

        Each layer receives a ``Call`` whose ``open()`` starts a fresh attempt of the
        layers inside it. Closing the returned generator closes every active layer,
        outermost first.
        """
        current = source
        for middleware in reversed(self.middlewares):
            current = _wrap_layer(middleware, provider, operation, model, current)
        return current()

    async def run_call(
        self,
        provider: str,
        operation: str,
        model: str | None,
        source: Callable[[], AsyncGenerator[CallEvent, None]],
    ) -> Any:
        """Run a restartable call to the end and return the response of the last ``Completed`` event."""
        completed: Completed[Any] | None = None
        async with aclosing(self.wrap_call(provider, operation, model, source)) as events:
            async for event in events:
                if isinstance(event, Completed):
                    completed = event
        if completed is None:
            raise RuntimeError("Middleware finished the call without a Completed event")
        return completed.response

    async def wrap(self, call: Call) -> AsyncGenerator[CallEvent, None]:
        """Pass a call's events through every middleware; the first is outermost.

        Each middleware gets a copy of ``call`` whose ``events`` are those of the next
        layer in. Closing the returned generator closes every layer, outermost first,
        so each sees an early exit at its ``yield``.
        """
        if call._open is not None:
            async with aclosing(self.wrap_call(call.provider, call.operation, call.model, call._open)) as events:
                async for event in events:
                    yield event
            return
        async with AsyncExitStack() as layers:
            events = call.events
            layers.push_async_callback(events.aclose)
            for middleware in reversed(self.middlewares):
                events = middleware(replace(call, events=events))
                layers.push_async_callback(events.aclose)
            async for event in events:
                yield event

    async def run(self, call: Call) -> Any:
        """Run a call to the end and return the response of the last ``Completed`` event."""
        completed: Completed[Any] | None = None
        async with aclosing(self.wrap(call)) as events:
            async for event in events:
                if isinstance(event, Completed):
                    completed = event
        if completed is None:
            raise RuntimeError("Middleware finished the call without a Completed event")
        return completed.response


class Provider:
    """An AI service reachable through one or more API formats.

    Credentials fall back to the ``{env_prefix}_API_KEY`` and
    ``{env_prefix}_API_BASE`` environment variables. The prefix defaults to
    ``REPUBLIC_{NAME}`` with hyphens as underscores, for example
    ``REPUBLIC_OPENAI`` or ``REPUBLIC_AZURE_OPENAI``.
    """

    name: ClassVar[str]
    DEFAULT_API_BASE: ClassVar[str]
    SUPPORTED_API_FORMATS: ClassVar[Sequence[ApiFormatName]]
    """The API formats this provider speaks, in order of preference within each kind of model."""
    MODELS_PATH: ClassVar[str | None] = "/models"
    """Where the model list is served, relative to ``api_base``; ``None`` when the service has none."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        auth: Auth | None = None,
        api_format: ApiFormatName | None = None,
        headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        env_prefix: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
        timeout: httpx2.Timeout | float = DEFAULT_TIMEOUT,
        max_retries: int = 2,
        retry_delay: float = 0.5,
        max_retry_delay: float = 60,
        middlewares: Sequence[Middleware] = (),
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if any(not math.isfinite(value) or value < 0 for value in (retry_delay, max_retry_delay)):
            raise ValueError("Retry delays must be finite and nonnegative")
        try:
            from republic.__version__ import __version__
        except ImportError:
            __version__ = "0.0.0"

        env_prefix = env_prefix or f"REPUBLIC_{self.name.upper().replace('-', '_')}"
        api_key = api_key or os.getenv(f"{env_prefix}_API_KEY")
        self.api_base = (api_base or os.getenv(f"{env_prefix}_API_BASE") or self.DEFAULT_API_BASE).rstrip("/")
        self.auth = auth or (self._api_key_auth(api_key) if api_key else None)
        if api_format is not None and api_format not in self.SUPPORTED_API_FORMATS:
            raise UnsupportedApiFormatError(
                f"Provider {self.name!r} supports {list(self.SUPPORTED_API_FORMATS)}, not {api_format!r}"
            )
        self.api_format = api_format
        """The preferred format for models of its kind; other kinds use their default."""
        self.headers = dict(headers or {})
        """Sent with every request, such as beta flags or gateway attribution headers."""
        self.headers.setdefault("User-Agent", f"python-republic/{__version__}")
        self.extra_body = dict(extra_body or {})
        """Merged into every chat request body, under the ``extra_body`` of each call."""
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.max_retry_delay = max_retry_delay
        from republic.middlewares.retry import RetryMiddleware

        effective_middlewares = list(middlewares)
        if max_retries > 0 and not any(isinstance(m, RetryMiddleware) for m in effective_middlewares):
            effective_middlewares.append(
                RetryMiddleware(
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                    max_retry_delay=max_retry_delay,
                )
            )
        self._middleware_stack = MiddlewareStack(self, effective_middlewares)
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._open_contexts: list[Provider | ChatModel | EmbeddingModel | ImageModel | DecisionModel] = []

    @property
    def is_closed(self) -> bool:
        """Whether this provider has been closed, independently of an external client."""
        return self._closed

    async def __aenter__(self) -> Self:
        self._open_context(self)
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self._close_context(self)

    async def close(self) -> None:
        """Close the provider and its internally created client; leave supplied clients open.

        Finish requests and exit stream contexts before closing. Close an owned
        client on the event loop that first used it. Repeated closes are harmless.
        """
        if self._closed:
            return
        self._check_client_loop()
        self._closed = True
        self._open_contexts.clear()
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()

    def _open_context(self, context: Provider | ChatModel | EmbeddingModel | ImageModel | DecisionModel) -> None:
        self._ensure_open()
        self._check_client_loop()
        # Record each entry so nested contexts for the same object stay open.
        self._open_contexts.append(context)

    async def _close_context(self, context: Provider | ChatModel | EmbeddingModel | ImageModel | DecisionModel) -> None:
        self._check_client_loop()
        if context not in self._open_contexts:
            return
        self._open_contexts.remove(context)
        if not self._open_contexts:
            await self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Provider is closed")

    def _check_client_loop(self) -> None:
        if self._client_loop is not None and self._client_loop is not asyncio.get_running_loop():
            raise RuntimeError("Use and close the provider on the event loop that created its HTTP client")

    def get_model(self, name: str, *, history: HistoryProtocol | None = None) -> ChatModel:
        from republic._models import ChatModel

        return ChatModel(self, name, self.select_api_format(ChatApiFormat, name), history=history)

    def get_embedding_model(self, name: str) -> EmbeddingModel:
        from republic._models import EmbeddingModel

        return EmbeddingModel(self, name, self.select_api_format(EmbeddingApiFormat, name))

    def get_image_model(self, name: str) -> ImageModel:
        from republic._models import ImageModel

        return ImageModel(self, name, self.select_api_format(ImageApiFormat, name))

    def get_decision_model(self, name: str) -> DecisionModel:
        from republic._models import DecisionModel

        return DecisionModel(self, name, self.select_api_format(DecisionApiFormat, name))

    async def list_models(self) -> list[ModelInfo]:
        """List the models the service offers to these credentials, following every page."""
        models: list[ModelInfo] = []
        params: dict[str, str] | None = self._models_params(None)
        started = False

        async def fetch() -> AsyncGenerator[CallEvent, None]:
            nonlocal params, started
            if self.MODELS_PATH is None:
                raise UnsupportedFeatureError(f"Provider {self.name!r} cannot list models")
            api_format = _API_FORMATS[self.api_format or self.SUPPORTED_API_FORMATS[0]]
            headers = {**api_format.headers, **self.headers}
            auth = httpx2.USE_CLIENT_DEFAULT if self.auth is None else self.auth
            client = self._client()
            if not started:
                started = True

            while params is not None:
                try:
                    response = await client.get(
                        f"{self.api_base}{self.MODELS_PATH}", params=params, headers=headers, auth=auth
                    )
                except httpx2.RequestError as exc:
                    raise _connection_error(exc) from exc
                if response.is_error:
                    raise APIStatusError(response.status_code, response.text, headers=response.headers)
                data = response.json()
                models.extend(self._parse_models(data))
                params = self._models_params(data)
            yield Completed(models)

        return await self._middleware_stack.run_call(self.name, "list_models", None, fetch)

    def _models_params(self, previous: Any) -> dict[str, str] | None:
        """Query parameters for the next page of models, or ``None`` when ``previous`` was the last.

        ``previous`` is ``None`` before the first page. Override for paginated lists.
        """
        return {} if previous is None else None

    def _parse_models(self, data: Any) -> list[ModelInfo]:
        """Read one page of models. Accepts the common ``data`` and ``models`` list shapes."""
        items = data if isinstance(data, list) else data.get("data") or data.get("models") or []
        models = []
        for item in items:
            model_id = item.get("id") or item.get("name")
            display_name = item.get("display_name") or item.get("displayName") or item.get("name")
            models.append(ModelInfo(model_id, None if display_name == model_id else display_name, item))
        return models

    def _api_key_auth(self, api_key: str) -> Auth:
        """Authenticate requests with the API key. Override for other header schemes."""
        return HeaderAuth("Authorization", f"Bearer {api_key}")

    def select_api_format(self, format_kind: type[_FormatT], model: str) -> _FormatT:
        """Pick the API format used by ``model`` for one kind of model.

        The requested ``api_format`` wins, then the first format of the kind in
        ``SUPPORTED_API_FORMATS``. Override to return a format subclass whose
        hooks match this service, or to vary the format by model.
        """
        candidates = [self.api_format] if self.api_format is not None else []
        candidates.extend(self.SUPPORTED_API_FORMATS)
        for name in candidates:
            if isinstance(api_format := _API_FORMATS[name], format_kind):
                return api_format
        raise UnsupportedApiFormatError(f"Provider {self.name!r} supports no {format_kind.kind} API format")

    async def _post(self, api_format: ApiFormat, request: HttpRequest) -> httpx2.Response:
        """Send one request; raise ``APIStatusError`` for an error status."""
        response = await self._send(self._client(), api_format, request, stream=False)
        if response.is_error:
            raise APIStatusError(response.status_code, response.text, headers=response.headers)
        return response

    @asynccontextmanager
    async def _stream(self, api_format: ApiFormat, request: HttpRequest) -> AsyncGenerator[HttpStream]:
        """Open one streaming request; raise ``APIStatusError`` for an error status."""
        response = await self._send(self._client(), api_format, request, stream=True)
        try:
            if response.is_error:
                await response.aread()
                raise APIStatusError(response.status_code, response.text, headers=response.headers)
            end_marker = "[DONE]" if api_format.name in {"chat", "responses"} else None
            yield HttpStream(_response_events(response, end_marker), dict(response.headers))
        except httpx2.RequestError as exc:
            raise _connection_error(exc, headers=response.headers, after_response=not response.is_error) from exc
        finally:
            await response.aclose()

    def _client(self) -> httpx2.AsyncClient:
        self._ensure_open()
        self._check_client_loop()
        if self._http_client is None:
            # No await between checking and creating: concurrent tasks on this
            # event loop share the same client, including their first request.
            self._http_client = httpx2.AsyncClient(timeout=self.timeout)
            self._client_loop = asyncio.get_running_loop()
        return self._http_client

    def _prepare_request(
        self, api_format: ApiFormat, chat_request: ChatRequest, http_request: HttpRequest
    ) -> HttpRequest:
        """Adapt one built chat HTTP request with provider-specific headers or transport rules."""
        return http_request

    async def _send(
        self, client: httpx2.AsyncClient, api_format: ApiFormat, request: HttpRequest, *, stream: bool
    ) -> httpx2.Response:
        content: dict[str, Any] = (
            {"data": request.body, "files": list(request.files)} if request.files else {"json": request.body}
        )
        built = client.build_request(
            "POST",
            f"{self.api_base}{request.path}",
            params=request.params,
            headers={**api_format.headers, **self.headers, **request.headers},
            **content,
        )
        auth = httpx2.USE_CLIENT_DEFAULT if self.auth is None else self.auth
        try:
            return await client.send(built, auth=auth, stream=stream)
        except httpx2.RequestError as exc:
            raise _connection_error(exc) from exc


def _connection_error(
    exc: httpx2.RequestError, *, headers: Mapping[str, str] | None = None, after_response: bool = False
) -> APIConnectionError:
    error_type = APITimeoutError if isinstance(exc, httpx2.TimeoutException) else APIConnectionError
    return error_type(
        "Provider request timed out" if error_type is APITimeoutError else "Provider connection failed",
        headers=headers,
        after_response=after_response,
    )


async def _response_events(response: httpx2.Response, end_marker: str | None) -> AsyncIterator[ServerSentEvent]:
    try:
        async for event in iter_events(response.aiter_lines(), end_marker=end_marker, yield_end_marker=True):
            yield event
    except httpx2.RequestError as exc:
        raise _connection_error(exc, headers=response.headers, after_response=True) from exc

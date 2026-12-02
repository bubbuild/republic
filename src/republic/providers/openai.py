from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from republic.formats._base import ApiFormat, ChatRequest, HttpRequest
from republic.formats.chat import ChatFormat

from .base import Provider, _FormatT


class OpenAI(Provider):
    name = "openai"
    DEFAULT_API_BASE = "https://api.openai.com/v1"
    SUPPORTED_API_FORMATS = ("responses", "chat", "embeddings", "images")
    _SUPPORTS_ULTRAFAST_RESPONSES: ClassVar[bool] = True

    def _prepare_request(
        self, api_format: ApiFormat, chat_request: ChatRequest, http_request: HttpRequest
    ) -> HttpRequest:
        if api_format.name not in {"chat", "responses"}:
            return http_request
        body = http_request.body
        fields = {}
        tier = chat_request.options.get("service_tier")
        can_use_ultrafast = api_format.name == "responses" and self._SUPPORTS_ULTRAFAST_RESPONSES
        if "service_tier" not in body and (
            tier in ("auto", "flex", "priority") or (tier == "ultrafast" and can_use_ultrafast)
        ):
            fields["service_tier"] = tier
        retention = chat_request.options.get("cache_retention")
        session_id = chat_request.options.get("session_id")
        if retention != "none" and session_id and "prompt_cache_key" not in body:
            fields["prompt_cache_key"] = session_id
        if retention == "long" and "prompt_cache_retention" not in body:
            fields["prompt_cache_retention"] = "24h"
        return replace(http_request, body={**body, **fields}) if fields else http_request


class OpenAICompatible(OpenAI):
    name = "openai-compatible"
    # Most OpenAI-compatible providers only support the chat format.
    SUPPORTED_API_FORMATS = ("chat",)
    CHAT_FORMAT: ClassVar[ChatFormat] = ChatFormat()
    """The chat format used for every model; set a subclass for a service's dialect."""

    def _prepare_request(
        self, api_format: ApiFormat, chat_request: ChatRequest, http_request: HttpRequest
    ) -> HttpRequest:
        # Generic OpenAI-compatible servers may reject OpenAI's cache and service tier fields.
        return http_request

    def select_api_format(self, format_kind: type[_FormatT], model: str) -> _FormatT:
        api_format = super().select_api_format(format_kind, model)
        if isinstance(api_format, ChatFormat) and isinstance(self.CHAT_FORMAT, format_kind):
            return self.CHAT_FORMAT
        return api_format

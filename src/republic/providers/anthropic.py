from __future__ import annotations

from dataclasses import replace
from typing import Any

from republic.auth import Auth, HeaderAuth
from republic.formats._base import ApiFormat, ChatRequest, HttpRequest

from .base import Provider


class Anthropic(Provider):
    name = "anthropic"
    DEFAULT_API_BASE = "https://api.anthropic.com/v1"
    SUPPORTED_API_FORMATS = ("messages",)

    def _prepare_request(
        self, api_format: ApiFormat, chat_request: ChatRequest, http_request: HttpRequest
    ) -> HttpRequest:
        # Messages accepts auto and standard_only, not speed modes as service tiers.
        if (
            api_format.name == "messages"
            and chat_request.options.get("service_tier") == "auto"
            and "service_tier" not in http_request.body
        ):
            return replace(http_request, body={**http_request.body, "service_tier": "auto"})
        return http_request

    def _api_key_auth(self, api_key: str) -> Auth:
        return HeaderAuth("x-api-key", api_key)

    def _models_params(self, previous: Any) -> dict[str, str] | None:
        if previous is None:
            return {"limit": "1000"}
        return {"limit": "1000", "after_id": previous["last_id"]} if previous.get("has_more") else None

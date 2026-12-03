from __future__ import annotations

import pytest

from republic import ChatModel, ServiceTier
from republic.formats import ApiFormatName
from republic.providers import (
    Anthropic,
    AzureOpenAI,
    Codex,
    Google,
    Magpie,
    OpenAI,
    OpenAICompatible,
    OpenRouter,
    Provider,
)
from tests.conftest import FakeService

CHAT_REPLY = {"choices": [{"message": {"content": "ok"}}]}
RESPONSES_REPLY = {"id": "resp_1", "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
REPLIES = {
    "chat": CHAT_REPLY,
    "responses": RESPONSES_REPLY,
    "messages": {
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "gemini": {"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}]},
}


def make_model(service: FakeService, provider: type[Provider], api_format: ApiFormatName) -> ChatModel:
    if provider is Codex:
        service.reply_events([{"type": "response.completed", "response": RESPONSES_REPLY}])
    else:
        service.reply_json(REPLIES[api_format])
    return provider(
        api_key="key", api_base="https://provider.example/v1", api_format=api_format, http_client=service.client()
    ).get_model("test-model")


@pytest.mark.parametrize(
    ("provider", "api_format", "supported"),
    [
        (Codex, "responses", ("priority", "ultrafast")),
        (OpenAI, "chat", ("auto", "flex", "priority")),
        (OpenAI, "responses", ("auto", "flex", "priority", "ultrafast")),
        (AzureOpenAI, "chat", ("auto", "flex", "priority")),
        (AzureOpenAI, "responses", ("auto", "flex", "priority")),
        (OpenAICompatible, "chat", ()),
        (Magpie, "chat", ("auto", "flex", "priority", "ultrafast")),
        (Magpie, "responses", ("auto", "flex", "priority", "ultrafast")),
        (Magpie, "messages", ()),
        (Anthropic, "messages", ("auto",)),
        (OpenRouter, "chat", ("auto", "flex", "priority", "ultrafast")),
        (OpenRouter, "responses", ("auto", "flex", "priority", "ultrafast")),
        (OpenRouter, "messages", ("flex", "priority", "ultrafast")),
        (Google, "gemini", ()),
    ],
)
@pytest.mark.parametrize("tier", [None, "default", "auto", "flex", "priority", "ultrafast"])
async def test_service_tier_mapping(
    service: FakeService,
    provider: type[Provider],
    api_format: ApiFormatName,
    supported: tuple[ServiceTier, ...],
    tier: ServiceTier | None,
) -> None:
    model = make_model(service, provider, api_format)

    await model.chat("Hi", service_tier=tier, cache_retention="none")

    body = service.body()
    if tier in supported:
        assert body["service_tier"] == tier
    else:
        assert "service_tier" not in body
    assert "speed" not in body


@pytest.mark.parametrize(
    ("provider", "api_format", "tier", "wire_value"),
    [
        (Codex, "responses", "priority", "default"),
        (OpenAI, "chat", "flex", None),
        (OpenAI, "responses", "ultrafast", "flex"),
        (AzureOpenAI, "responses", "default", "default"),
        (OpenAICompatible, "chat", "priority", "custom-tier"),
        (Magpie, "responses", "ultrafast", "default"),
        (Anthropic, "messages", "auto", "standard_only"),
        (OpenRouter, "chat", "priority", "fast"),
        (OpenRouter, "messages", "ultrafast", "priority"),
    ],
)
async def test_extra_body_overrides_service_tier(
    service: FakeService, provider: type[Provider], api_format: ApiFormatName, tier: ServiceTier, wire_value: str | None
) -> None:
    model = make_model(service, provider, api_format)

    await model.chat("Hi", service_tier=tier, extra_body={"service_tier": wire_value})

    assert service.body()["service_tier"] == wire_value


async def test_stream_service_tier_does_not_carry_over_to_later_calls(service: FakeService) -> None:
    service.reply_events([{"choices": [{"delta": {"content": "ok"}}]}, "[DONE]"])
    service.reply_json(CHAT_REPLY)
    model = OpenAI(api_key="key", api_format="chat", http_client=service.client()).get_model("test-model")

    async with model.stream(
        "Hi", reasoning_effort="low", service_tier="priority", session_id="sess-1", cache_retention="long"
    ) as stream:
        async for _ in stream:
            pass
    await model.chat("Hi")

    assert service.body(0)["service_tier"] == "priority"
    assert service.body(0)["reasoning_effort"] == "low"
    assert service.body(0)["prompt_cache_key"] == "sess-1"
    assert service.body(0)["prompt_cache_retention"] == "24h"
    assert "service_tier" not in service.body(1)

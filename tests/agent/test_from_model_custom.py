"""from_model with custom providers: prefix routing and llm matching."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from novakit import Agent
from novakit.llm import LLMProvider, OllamaProvider, ProviderConfigError
from novakit.llm.provider import ChatStreamEvent, Done, Error, TextDelta


class FakeProvider(LLMProvider):
    """Minimal custom provider answering one fixed turn."""

    provider_name = "custom"

    def __init__(self, api_key: str | None = None, **extra: Any) -> None:
        self.api_key = api_key
        self.extra = extra

    async def chat(
        self,
        messages: list,
        model: str = "gpt-4o",
        stream: bool = False,
        tools: list[dict] | None = None,
        *,
        abort_event: asyncio.Event | None = None,
        session_id: str | None = None,
        reasoning_effort: str | None = None,
        **kwargs: object,
    ) -> Done | Error:
        return Done(content="hello")

    async def chat_stream(
        self,
        messages: list,
        model: str = "gpt-4o",
        tools: list[dict] | None = None,
        abort_event: asyncio.Event | None = None,
        total_timeout_seconds: int | None = None,
        session_id: str | None = None,
        reasoning_effort: str | None = None,
        **kwargs: object,
    ) -> AsyncGenerator[ChatStreamEvent, None]:
        yield TextDelta(content="hello")
        yield Done(content="hello")

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return max(1, len(text) // 4)


@pytest.mark.asyncio
async def test_custom_prefix_builds_and_runs() -> None:
    agent = Agent.from_model("custom:my-model", providers={"custom": FakeProvider})
    assert agent.config.model == "my-model"
    assert agent.config.provider == "custom"
    assert agent.effective_provider == "custom"
    result = await agent.run("hi")
    assert result.text == "hello"
    assert result.stop_reason == "completed"


def test_custom_prefix_case_insensitive() -> None:
    agent = Agent.from_model("Custom:my-model", providers={" custom ": FakeProvider})
    assert agent.config.provider == "custom"
    assert agent.config.model == "my-model"


def test_custom_prefix_with_llm_matches_without_mapping() -> None:
    agent = Agent.from_model("custom:my-model", llm=FakeProvider())
    assert agent.config.provider == "custom"
    assert agent.config.model == "my-model"


def test_custom_prefix_mismatch_still_rejected() -> None:
    with pytest.raises(ProviderConfigError, match="other"):
        Agent.from_model("other:model", llm=FakeProvider())
    with pytest.raises(ValueError, match="does not match"):
        Agent.from_model("openai:gpt-x", llm=FakeProvider())


def test_builtin_prefix_llm_mismatch_unchanged() -> None:
    with pytest.raises(ValueError, match="anthropic"):
        Agent.from_model("anthropic:claude-x", llm=OllamaProvider())


def test_custom_prefix_without_providers_still_rejected() -> None:
    with pytest.raises(ProviderConfigError, match="openai"):
        Agent.from_model("custom:my-model")


def test_custom_provider_options_forward_credentials() -> None:
    agent = Agent.from_model(
        "custom:my-model",
        providers={"custom": FakeProvider},
        provider_options={"api_key": "k"},
    )
    assert isinstance(agent.llm, FakeProvider)
    assert agent.llm.api_key == "k"


def test_custom_factory_type_error_surfaced() -> None:
    def strict() -> FakeProvider:
        return FakeProvider()

    with pytest.raises(TypeError):
        Agent.from_model(
            "custom:my-model",
            providers={"custom": strict},
            provider_options={"api_key": "k"},
        )

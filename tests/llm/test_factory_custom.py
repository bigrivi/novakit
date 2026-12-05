"""Custom-provider factory extension: mapping priority and env isolation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from novakit.llm import (
    LLMProvider,
    OpenAIProvider,
    ProviderConfigError,
    create_provider,
    normalize_provider_name,
)
from novakit.llm.provider import ChatStreamEvent, Done, Error, TextDelta


class FakeProvider(LLMProvider):
    """Minimal custom provider recording its construction keywords."""

    provider_name = "custom"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        **extra: Any,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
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
        return Done(content="hi")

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
        yield TextDelta(content="hi")
        yield Done(content="hi")

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return max(1, len(text) // 4)


def test_custom_class_carrier() -> None:
    provider = create_provider("custom", providers={"custom": FakeProvider})
    assert isinstance(provider, FakeProvider)
    assert provider.provider_name == "custom"


def test_custom_lambda_carrier_receives_options() -> None:
    seen: dict[str, Any] = {}

    def factory(**kwargs: Any) -> FakeProvider:
        seen.update(kwargs)
        return FakeProvider()

    provider = create_provider(
        "Custom",
        providers={"custom": factory},
        api_key="k",
        base_url="http://x",
        timeout_seconds=5,
    )
    assert isinstance(provider, FakeProvider)
    assert seen == {
        "api_key": "k",
        "base_url": "http://x",
        "timeout_seconds": 5,
    }


def test_custom_factory_never_reads_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-sentinel")
    seen: dict[str, Any] = {}

    def factory(**kwargs: Any) -> FakeProvider:
        seen.update(kwargs)
        return FakeProvider(**kwargs)

    provider = create_provider("custom", providers={"custom": factory})
    assert isinstance(provider, FakeProvider)
    assert "api_key" not in seen
    assert provider.api_key is None


def test_explicit_api_key_reaches_custom_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-sentinel")
    provider = create_provider(
        "custom", api_key="explicit", providers={"custom": FakeProvider}
    )
    assert isinstance(provider, FakeProvider)
    assert provider.api_key == "explicit"


def test_mapping_overrides_builtin_without_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-sentinel")
    seen: dict[str, Any] = {}

    def factory(**kwargs: Any) -> FakeProvider:
        seen.update(kwargs)
        return FakeProvider()

    provider = create_provider("openai", providers={"openai": factory})
    assert isinstance(provider, FakeProvider)
    assert not isinstance(provider, OpenAIProvider)
    assert "api_key" not in seen


def test_unknown_name_lists_custom_names() -> None:
    with pytest.raises(ProviderConfigError, match="custom"):
        create_provider("nope", providers={"custom": FakeProvider})


def test_normalize_extra_hit_and_fold() -> None:
    assert normalize_provider_name("Custom", extra=["custom"]) == "custom"
    assert normalize_provider_name(" custom ", extra={"CUSTOM"}) == "custom"


def test_normalize_extra_miss_lists_extra() -> None:
    with pytest.raises(ProviderConfigError, match="custom"):
        normalize_provider_name("nope", extra=["custom"])
    with pytest.raises(ProviderConfigError, match="openai"):
        normalize_provider_name("nope")

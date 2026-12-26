"""Temperature is a per-call contract: AgentConfig -> core -> provider wire."""

from __future__ import annotations

from typing import Any

import pytest

from novakit.agent.config import AgentConfig
from novakit.agent.core import Agent
from novakit.llm.provider import Done, LLMProvider, TextDelta
from novakit.llm.providers.anthropic import AnthropicProvider
from novakit.llm.providers.ollama import OllamaProvider
from novakit.llm.providers.openai_chat import OpenAIProvider


class _RecordingProvider(LLMProvider):
    """Provider capturing call kwargs, mimicking a host custom provider."""

    provider_name = "recording"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat(self, messages, model="m", stream=False, tools=None, **kwargs):
        self.calls.append(dict(kwargs))
        return Done(content="ok")

    def chat_stream(self, messages, model="m", tools=None, **kwargs):
        self.calls.append(dict(kwargs))
        return self._stream()

    async def _stream(self):
        yield TextDelta(content="ok")
        yield Done(content="ok")

    async def count_tokens(self, text, model=None) -> int:
        return len(text)


async def _collect(agent: Agent) -> None:
    async for _ in agent.chat_stream("hello"):
        pass


def test_default_temperature_sends_nothing() -> None:
    body = OllamaProvider(base_url="http://x")._build_body([], "m")
    assert "temperature" not in body
    assert AgentConfig().temperature is None


def test_ollama_build_body_carries_per_call_temperature() -> None:
    provider = OllamaProvider(base_url="http://x", request_options={"temperature": 0.5})
    body = provider._build_body([], "m", temperature=0.0)
    assert body["temperature"] == 0.0
    assert provider.request_options == {"temperature": 0.5}


def test_openai_build_body_carries_per_call_temperature() -> None:
    provider = OpenAIProvider(api_key="k", request_options={"temperature": 0.5})
    body = provider._build_body([], "m", temperature=0.0)
    assert body["temperature"] == 0.0
    assert provider.request_options == {"temperature": 0.5}


def test_anthropic_build_body_carries_per_call_temperature() -> None:
    provider = AnthropicProvider(api_key="k")
    body = provider._build_body([], "m", temperature=0.0)
    assert body["temperature"] == 0.0


@pytest.mark.asyncio
async def test_agent_config_temperature_reaches_provider_call() -> None:
    provider = _RecordingProvider()
    agent = Agent(AgentConfig(model="m", temperature=0.0), provider)
    await _collect(agent)
    assert provider.calls[0].get("temperature") == 0.0


@pytest.mark.asyncio
async def test_agent_config_default_temperature_not_passed() -> None:
    provider = _RecordingProvider()
    agent = Agent(AgentConfig(model="m"), provider)
    await _collect(agent)
    assert "temperature" not in provider.calls[0]

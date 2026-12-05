"""D9: provider_name wiring and effective_provider fallback."""

from __future__ import annotations

import logging

import pytest

from novakit import Agent, AgentConfig, AgentOptions, CoreAgentConfig
from novakit.llm import (
    AnthropicProvider,
    FakerLLMProvider,
    LLMProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenAIResponsesProvider,
    ToolResult,
)
from novakit.llm.provider import PROVIDER_TYPE_OPENAI_RESPONSE
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


def test_base_provider_name_defaults_to_empty() -> None:
    assert LLMProvider.provider_name == ""


def test_builtin_provider_names() -> None:
    assert OpenAIProvider.provider_name == "openai"
    assert OpenAIResponsesProvider.provider_name == PROVIDER_TYPE_OPENAI_RESPONSE
    assert PROVIDER_TYPE_OPENAI_RESPONSE == "openai-response"
    assert AnthropicProvider.provider_name == "anthropic"
    assert OllamaProvider.provider_name == "ollama"


def test_faker_leaves_provider_name_empty() -> None:
    assert FakerLLMProvider.provider_name == ""


def test_empty_config_falls_back_to_llm_name() -> None:
    agent = Agent(CoreAgentConfig(model="llama3.1"), OllamaProvider())
    assert agent.effective_provider == "ollama"


def test_missing_llm_gives_empty_effective() -> None:
    agent = Agent(CoreAgentConfig(model="m"), None)
    assert agent.effective_provider == ""


def test_explicit_config_wins_without_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        agent = Agent(CoreAgentConfig(model="x", provider="ollama"), OllamaProvider())
    assert agent.effective_provider == "ollama"
    assert agent.config.provider == "ollama"
    assert [
        record for record in caplog.records if "differs from LLM" in record.getMessage()
    ] == []


def test_mismatch_warns_once_naming_both_values(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        agent = Agent(AgentConfig(model="x", provider="custom"), OllamaProvider())
    assert agent.effective_provider == "custom"
    matches = [
        record for record in caplog.records if "differs from LLM" in record.getMessage()
    ]
    assert len(matches) == 1
    assert "'custom'" in matches[0].getMessage()
    assert "'ollama'" in matches[0].getMessage()


def _differs_warnings(caplog) -> list:
    return [
        record for record in caplog.records if "differs from LLM" in record.getMessage()
    ]


def test_openai_compatible_alias_no_warning(caplog) -> None:
    """Nova passes provider="openai-compatible" with OpenAIProvider."""
    with caplog.at_level(logging.WARNING):
        agent = Agent(
            AgentConfig(model="x", provider="openai-compatible"), OpenAIProvider()
        )
    assert agent.effective_provider == "openai-compatible"
    assert _differs_warnings(caplog) == []


def test_openai_compatible_alias_case_insensitive(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        agent = Agent(
            CoreAgentConfig(model="x", provider=" OpenAI-Compatible "),
            OpenAIProvider(),
        )
    assert agent.effective_provider == " OpenAI-Compatible "
    assert _differs_warnings(caplog) == []


def test_openai_responses_alias_no_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        agent = Agent(
            CoreAgentConfig(model="x", provider="openai-responses"),
            OpenAIResponsesProvider(),
        )
    assert agent.effective_provider == "openai-responses"
    assert _differs_warnings(caplog) == []


class _NamedScripted(ScriptedProvider):
    provider_name = "named-probe"


@pytest.mark.asyncio
async def test_tool_context_carries_effective_provider() -> None:
    seen: list[str] = []

    @tool(name="d9_echo_fallback", description="Echo the effective provider.")
    async def echo(turn_context=None) -> ToolResult:
        """Echo the effective provider."""
        seen.append(turn_context.provider)
        return ToolResult(content="ok")

    registry = ToolRegistry()
    registry.register(echo)
    agent = Agent(
        CoreAgentConfig(model="m"),
        _NamedScripted([Turn.tool_call("d9_echo_fallback", {}), Turn.text("done")]),
        options=AgentOptions(tools=registry),
    )
    result = await agent.run("go")
    assert result.stop_reason == "completed"
    assert seen == ["named-probe"]


@pytest.mark.asyncio
async def test_tool_context_carries_explicit_config() -> None:
    seen: list[str] = []

    @tool(name="d9_echo_explicit", description="Echo the effective provider.")
    async def echo(turn_context=None) -> ToolResult:
        """Echo the effective provider."""
        seen.append(turn_context.provider)
        return ToolResult(content="ok")

    registry = ToolRegistry()
    registry.register(echo)
    agent = Agent(
        CoreAgentConfig(model="m", provider="explicit"),
        _NamedScripted([Turn.tool_call("d9_echo_explicit", {}), Turn.text("done")]),
        options=AgentOptions(tools=registry),
    )
    result = await agent.run("go")
    assert result.stop_reason == "completed"
    assert seen == ["explicit"]

"""D2: Agent.from_model paths, conflicts, and tool/prompt merging."""

from __future__ import annotations

import pytest

from novakit import Agent, AgentOptions, CoreAgentConfig
from novakit.llm import (
    AnthropicProvider,
    OllamaProvider,
    OpenAIResponsesProvider,
    ToolResult,
)
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool

_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "OLLAMA_BASE_URL",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_prefix_only_builds_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    agent = Agent.from_model("anthropic:claude-sonnet-4-5", max_iterations=3)
    assert isinstance(agent.llm, AnthropicProvider)
    assert agent.config.model == "claude-sonnet-4-5"
    assert agent.config.provider == "anthropic"
    assert agent.effective_provider == "anthropic"
    assert agent.config.max_iterations == 3


def test_llm_only_reads_no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    agent = Agent.from_model("llama3.1", llm=OllamaProvider())
    assert agent.config.model == "llama3.1"
    assert agent.config.provider == "ollama"
    assert isinstance(agent.config, CoreAgentConfig)


def test_model_may_contain_slash_but_splits_on_first_colon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    agent = Agent.from_model("owner/repo-model", llm=OllamaProvider())
    assert agent.config.model == "owner/repo-model"


def test_matching_prefix_and_llm_ignores_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    agent = Agent.from_model(
        "openai-responses:gpt-x",
        llm=OpenAIResponsesProvider(api_key="k"),
    )
    assert agent.config.provider == "openai-response"
    assert agent.config.model == "gpt-x"


def test_prefix_llm_mismatch_names_both_values() -> None:
    with pytest.raises(ValueError, match="anthropic"):
        Agent.from_model("anthropic:claude-x", llm=OllamaProvider())


def test_bare_model_without_llm_lists_supported() -> None:
    with pytest.raises(ValueError, match="openai"):
        Agent.from_model("justamodel")


def test_empty_prefix_or_bare_rejected() -> None:
    with pytest.raises(ValueError, match="empty provider prefix"):
        Agent.from_model(":llama3.1", llm=OllamaProvider())
    with pytest.raises(ValueError, match="empty model name"):
        Agent.from_model("ollama:", llm=OllamaProvider())


def test_llm_plus_provider_options_rejected() -> None:
    with pytest.raises(ValueError, match="provider_options"):
        Agent.from_model(
            "ollama:llama3.1",
            llm=OllamaProvider(),
            provider_options={"timeout_seconds": 1},
        )


def test_tools_sequence_registers_and_dupes_fail() -> None:
    @tool(name="d2_alpha", description="Alpha.")
    async def alpha() -> ToolResult:
        """Alpha."""
        return ToolResult(content="a")

    @tool(name="d2_beta", description="Beta.")
    async def beta() -> ToolResult:
        """Beta."""
        return ToolResult(content="b")

    agent = Agent.from_model("m", llm=OllamaProvider(), tools=[alpha, beta])
    assert set(agent.tool_registry.tools) >= {"d2_alpha", "d2_beta"}

    @tool(name="d2_dupe", description="First.")
    async def first() -> ToolResult:
        """First."""
        return ToolResult(content="1")

    @tool(name="d2_dupe", description="Second.")
    async def second() -> ToolResult:
        """Second."""
        return ToolResult(content="2")

    with pytest.raises(ValueError, match="d2_dupe"):
        Agent.from_model("m", llm=OllamaProvider(), tools=[first, second])


def test_tools_registry_instance_passes_through() -> None:
    registry = ToolRegistry()
    agent = Agent.from_model("m", llm=OllamaProvider(), tools=registry)
    assert agent.tool_registry is registry


def test_unnamed_tool_rejected() -> None:
    async def anonymous() -> ToolResult:
        return ToolResult(content="x")

    anonymous.__name__ = ""
    with pytest.raises(ValueError, match="must be named"):
        Agent.from_model("m", llm=OllamaProvider(), tools=[anonymous])


def test_tools_and_options_tools_rejected() -> None:
    @tool(name="d2_gamma", description="Gamma.")
    async def gamma() -> ToolResult:
        """Gamma."""
        return ToolResult(content="g")

    with pytest.raises(ValueError, match=r"options\.tools"):
        Agent.from_model(
            "m",
            llm=OllamaProvider(),
            tools=[gamma],
            options=AgentOptions(tools=ToolRegistry()),
        )


def test_system_prompt_conflict_rejected() -> None:
    with pytest.raises(ValueError, match="system_prompt"):
        Agent.from_model(
            "m",
            llm=OllamaProvider(),
            system_prompt="a",
            options=AgentOptions(system_prompt="b"),
        )


def test_options_passthrough_merges() -> None:
    registry = ToolRegistry()
    agent = Agent.from_model(
        "m",
        llm=OllamaProvider(),
        options=AgentOptions(system_prompt="sp", tools=registry),
    )
    assert agent.tool_registry is registry


@pytest.mark.asyncio
async def test_scripted_provider_runs_one_turn() -> None:
    agent = Agent.from_model("fake", llm=ScriptedProvider([Turn.text("hello")]))
    result = await agent.run("hi")
    assert result.text == "hello"
    assert result.stop_reason == "completed"

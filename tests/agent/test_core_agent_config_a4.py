"""A4: CoreAgentConfig fields, defaults, and protocol conformance."""

from __future__ import annotations

import dataclasses

import pytest

from novakit import Agent, CoreAgentConfig, CoreConfig
from novakit.agent import AgentConfig
from novakit.llm import OllamaProvider


def test_model_is_required() -> None:
    with pytest.raises(TypeError):
        CoreAgentConfig()  # type: ignore[call-arg]


def test_defaults() -> None:
    config = CoreAgentConfig(model="llama3.1")
    assert config.provider == ""
    assert config.max_iterations == 100
    assert config.reasoning_effort is None
    assert config.temperature is None


def test_max_iterations_matches_agent_config() -> None:
    assert CoreAgentConfig(model="m").max_iterations == AgentConfig().max_iterations


def test_satisfies_core_config_protocol() -> None:
    assert isinstance(CoreAgentConfig(model="m"), CoreConfig)


def test_plain_dataclass_like_agent_config() -> None:
    assert dataclasses.is_dataclass(CoreAgentConfig)
    fields = list(CoreAgentConfig.__dataclass_fields__)
    assert fields == [
        "model",
        "provider",
        "max_iterations",
        "reasoning_effort",
        "temperature",
    ]
    config = CoreAgentConfig("m", "ollama", 5, "high", 0.0)
    assert (
        config.model,
        config.provider,
        config.max_iterations,
        config.reasoning_effort,
        config.temperature,
    ) == ("m", "ollama", 5, "high", 0.0)


def test_agent_accepts_core_agent_config() -> None:
    agent = Agent(CoreAgentConfig(model="m"), OllamaProvider())
    assert agent.config.model == "m"
    assert agent.effective_provider == "ollama"


def test_agent_config_untouched() -> None:
    assert list(AgentConfig.__dataclass_fields__) == [
        "model",
        "provider",
        "max_iterations",
        "max_tokens",
        "temperature",
        "tools",
        "memory_review_interval",
        "reasoning_effort",
        "shell_review",
        "permission_mode",
        "shell_read_only",
    ]

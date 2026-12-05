"""D9b: AgentOptions.compaction shortcut wiring."""

from __future__ import annotations

import pytest

from novakit import Agent, AgentOptions, CoreAgentConfig
from novakit.agent.ports import AgentPorts
from novakit.compaction.compactor import DefaultCompactor
from novakit.compaction.config import CompactionConfig
from novakit.compaction.store import MemoryCompactionStore
from novakit.llm import OllamaProvider
from novakit.session import InMemorySession
from novakit.tools import ToolRegistry


def _manual_compactor() -> DefaultCompactor:
    return DefaultCompactor(
        model="m",
        provider="ollama",
        store=MemoryCompactionStore(InMemorySession()),
        config=CompactionConfig(),
    )


def test_compaction_shortcut_builds_default_compactor() -> None:
    agent = Agent(
        CoreAgentConfig(model="llama3.1"),
        OllamaProvider(),
        options=AgentOptions(compaction=CompactionConfig()),
    )
    assert isinstance(agent._compactor, DefaultCompactor)
    assert agent._compactor.model == "llama3.1"
    assert agent._compactor.provider == "ollama"


def test_compaction_shortcut_uses_explicit_config() -> None:
    agent = Agent(
        CoreAgentConfig(model="m", provider="custom"),
        OllamaProvider(),
        options=AgentOptions(compaction=CompactionConfig()),
    )
    assert isinstance(agent._compactor, DefaultCompactor)
    assert agent._compactor.provider == "custom"


def test_compaction_shortcut_rejects_double_compactor() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        Agent(
            CoreAgentConfig(model="m"),
            OllamaProvider(),
            options=AgentOptions(
                compaction=CompactionConfig(),
                ports=AgentPorts(compactor=_manual_compactor()),
            ),
        )


def test_compaction_shortcut_rejects_non_memory_session() -> None:
    with pytest.raises(ValueError, match="需要显式 compactor"):
        Agent(
            CoreAgentConfig(model="m"),
            OllamaProvider(),
            options=AgentOptions(
                session=object(),  # type: ignore[arg-type]
                compaction=CompactionConfig(),
            ),
        )


def test_no_compaction_shortcut_leaves_compactor_empty() -> None:
    agent = Agent(CoreAgentConfig(model="m"), OllamaProvider())
    assert agent._compactor is None


def test_explicit_ports_compactor_still_works() -> None:
    first = Agent(CoreAgentConfig(model="m"), OllamaProvider())
    assert first._compactor is None
    second = Agent(
        CoreAgentConfig(model="m"),
        OllamaProvider(),
        options=AgentOptions(tools=ToolRegistry()),
    )
    assert second._compactor is None

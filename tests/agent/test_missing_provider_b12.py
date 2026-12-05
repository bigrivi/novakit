"""B12: missing LLM must fail before any session/message side effect."""

from __future__ import annotations

import pytest

from novakit import Agent, AgentConfig


@pytest.mark.asyncio
async def test_b12_missing_provider_raises_before_side_effects() -> None:
    # Arrange: agent without provider; ctor must accept llm=None.
    agent = Agent(AgentConfig(model="test"), None)
    assert agent.session.get_current_session() is None

    # Act: chat must fail.
    with pytest.raises(Exception) as exc_info:
        async for _ in agent.chat_stream("hello"):
            pass

    # Assert: new MissingProviderError, text keeps legacy prefix, catchable as RuntimeError.
    from novakit.agent import MissingProviderError

    assert isinstance(exc_info.value, MissingProviderError)
    assert isinstance(exc_info.value, RuntimeError)
    assert str(exc_info.value).startswith("Agent has no LLM provider")
    # Assert: no new session, no messages.
    assert agent.session.get_current_session() is None
    assert await agent.session.get_messages() == []


@pytest.mark.asyncio
async def test_b12_old_except_runtimeerror_still_catches() -> None:
    # Arrange.
    agent = Agent(AgentConfig(model="test"), None)
    # Act/Assert: legacy handler keeps working.
    try:
        async for _ in agent.chat_stream("hello"):
            pass
        raise AssertionError("expected provider error")
    except RuntimeError as error:
        assert str(error).startswith("Agent has no LLM provider")


def test_b12_ctor_accepts_none_llm() -> None:
    # Arrange/Act: must not raise at construction.
    agent = Agent(AgentConfig(model="test"), None)
    # Assert.
    assert agent.llm is None
